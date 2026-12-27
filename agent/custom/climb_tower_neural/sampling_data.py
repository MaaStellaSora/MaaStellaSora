"""Run-scoped game observations and confirmed actions for state-space research."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import uuid

from .research_compaction import compact_preset, snapshot
from .research_journal import ObservationWriteError, ResearchJournal, timestamp
from .research_store import ResearchStore
from .sample_upload import SampleUpload
from .sampling_evidence import ObservedInventory, ReadCapture
from .sampling_rewards import SamplingRewards, reward_candidates
from .session import RunSession


class SamplingCollector:
    def __init__(self, app_dir, logger, *, session=None):
        self.app_dir, self.logger = Path(app_dir), logger
        self.session = session if session is not None else RunSession()
        config_path = self.app_dir / "agent/agent_config/tower_sampling.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
            if not isinstance(config, dict):
                raise ValueError("Sampling config must be a JSON object")
        except (OSError, ValueError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_config_load_failed", {"error": str(error)})
            config = {"enabled": False}
        self.available = config.get("enabled", True)
        self.enabled = False
        self._loaded = False
        self.directory = self.app_dir / "debug/tower_sampling"
        self.journal = ResearchJournal(self.directory, logger, app_dir=self.app_dir)
        self.research_store = ResearchStore(self.directory, logger)
        self.session_id = uuid.uuid4().hex
        self.task_id = None
        self.lock = self.journal.lock
        self.reads = ReadCapture(self.session, lambda: self.recording)
        self.inventory = ObservedInventory()
        self.last_wallet = None
        self._last_pool_observation = None
        self._initial_pool_order_evidence = []
        self.preset = None
        self.preset_id = None
        self.target_vector = None
        self.language = "unknown"
        self.run_metadata = {}
        self.rewards = SamplingRewards(self.session)
        self._finish_holds = 0
        self._deferred_finish = None
        self.settlement_seen = False
        self.settlement_result = None
        self.stock_scan_id = None
        self.upload = None

    def context(self, context):
        return self.reads.context(context) if self.enabled else context

    @property
    def run(self):
        return self.journal.active_run

    def note_observation(self, event_type, **payload):
        with self.lock:
            if self.recording:
                if (event_type == "note_source_started" and payload.get("source_type") == "battle"
                        and payload.get("floor_complete")):
                    self.rewards.close_event_reward()
                return self.emit(event_type, **payload)

    def shop_entered(self):
        with self.lock:
            if self.recording:
                self.rewards.close_event_reward()
                return self.emit("lifecycle_observed", lifecycle_type="shop_entry")

    @property
    def recording(self):
        """Whether this task records and a tower screen confirmed its run."""
        return self.enabled and self.journal.run_confirmed

    def emit(self, event_type, *, record_id=None, **payload):
        if not self.enabled:
            return
        try:
            with self.lock:
                try:
                    return self.journal.append_observation(event_type, payload, record_id=record_id,
                        session_id=self.session_id, task_id=self.task_id, language=self.language,
                        preset_id=self.preset_id, target_vector_complete=self.target_vector is not None)
                except ObservationWriteError as error:
                    if error.gap_start is not None:
                        self.inventory.uncertain("journal_record_missing", from_sequence=error.gap_start)
                    raise
        except (OSError, TypeError, ValueError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_record_failed", {"error": str(error)})

    def record_wallet(self, observation):
        """Record the UI's final wallet reading without interpreting its OCR again."""
        if not self.recording:
            return
        read = self.reads.current
        fields = dict(read_kind=read.kind, **read.links) if read else {}
        fields.update(observation)
        observation_id = fields.pop("observation_id")
        fields["preceding_event_id"] = self.rewards.event_context().get("event_id")
        self.last_wallet = dict(fields, record_id=self.emit("wallet_observed", record_id=observation_id, **fields))
        if read:
            read.wallet = self.last_wallet

    def owned_fields(self):
        return self.inventory.fields()

    def begin_task(self, language, *, recording=True, uploading=False, concerto_weight=0.0, model_id=None):
        """Apply this task's recording and upload choices to an empty recorder."""
        self.revoke_upload()
        self._retry_archives()
        self.enabled = bool(self.available and recording)
        if self.enabled and not self._loaded:
            self._load()
        self._retry_archives()
        self._reset_run_observations()
        if not self.enabled:
            return
        self._release_session("$agent.custom.action.climb_tower_neural.sampling_journal_cleanup_failed")
        self.task_id = uuid.uuid4().hex
        self.language = language
        self.run_metadata = {"concerto_weight": concerto_weight}
        if model_id is not None:
            self.run_metadata["model_id"] = model_id
        interface = self.app_dir / "interface.json"
        if interface.is_file():
            version = json.loads(interface.read_text(encoding="utf-8-sig")).get("version")
            if version:
                self.run_metadata["maa_version"] = version
        self.preset = self.preset_id = self.target_vector = None
        self._initial_pool_order_evidence = []
        self.emit("task_start", strategy="value_model", observation_policy="stable_pages_only_v1")
        if uploading:
            self._start_upload()

    def end_task(self, reason, *, task_status=None):
        """Archive an open run, then stay silent until the next task opts in."""
        if task_status is None:
            self.finish_at_boundary(reason)
        elif self.enabled:
            self.finish_at_boundary("task_ended_without_settlement", task_status=task_status)
            if self.emit("task_end", **task_status) is not None and not self.run:
                self._release_session("$agent.custom.action.climb_tower_neural.sampling_database_failed")
        self.enabled = False

    def _release_session(self, failure):
        """Recycle the task-level records once no open run refers to them."""
        try:
            with self.lock:
                self.research_store.release_session(self.session_id)
        except (OSError, TypeError, ValueError) as error:
            self.logger.error(failure, {"error": str(error)})

    def _load(self):
        """Archive runs that an ended Agent left open, once per process."""
        try:
            self.recover_interrupted()
            self._loaded = True
            self.logger.debug("Tower game recording enabled")
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            self.enabled = False
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_initialize_failed", {"error": str(error)})

    def revoke_upload(self):
        """Consent ends when any next task starts, before the previous run is archived."""
        if self.upload is not None:
            self.upload.set_consent(False)

    def _start_upload(self):
        try:
            if self.upload is None:
                self.upload = SampleUpload(self.app_dir, self.directory, self.logger)
            self.upload.set_consent(True)
            self.upload.start()
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.upload = None
            # Private settings may contain credentials; the reason is enough for diagnostics.
            self.logger.debug("Research uploader configuration unavailable (%s)", type(error).__name__)

    def bind_preset(self, preset):
        if not self.recording:
            return
        self.preset = compact_preset(snapshot(preset))
        self.target_vector = [level for pool in preset["pools"] for level in pool]
        self._initial_pool_order_evidence = [{key: row[key] for key in (
            "role", "character_id", "quality", "region", "status", "basis") if key in row}
            for row in preset.get("pool_order_evidence", [])]
        key = [{"role": m["role"], "character_id": m["character_id"], "targets": m["targets"]}
               for m in preset["party"]]
        self.preset_id = hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        self.emit("preset_observed", original_preset=self.preset, target_vector=self.target_vector,
                  source="in_game_bag_targets_OCR" if "bag_party" in preset else "in_game_current_preset_OCR")

    def initialize_bag_inventory(self, preset):
        """Import the complete visible stock without requiring unnamed non-target IDs."""
        if not self.recording:
            return
        self.inventory.initialize_bag_inventory(preset["initial_inventory"])
        self.emit("bag_inventory_observed", original_bag_party=[
            {key: member[key] for key in ("role", "obtained_count") if key in member}
            for member in preset.get("bag_party", [])],
            source="visible_bag_inventory", **self.owned_fields())

    def start_intent(self, node, run_id):
        with self.lock:
            self._reset_run_observations()
            if self.enabled:
                self._start_run(node, run_id)
            return run_id

    def confirm_start(self, evidence):
        """Confirm only the pending new run at its first successful entry anchor."""
        with self.lock:
            if not self.run or self.journal.run_confirmed:
                return False
            self.journal.confirm_start()
            self.inventory = ObservedInventory(full_start=True)
            record_id = self.emit("exploration_start_confirmed", full_run_start_observed=True,
                boundary_evidence=evidence, start_attempt_record_id=self.run.get("start_attempt_record_id"),
                **self.owned_fields())
            self.journal.record_start_confirmation(record_id)
            return True

    def _reset_run_observations(self):
        """Reset recording state; RunSession owns the runtime occurrences."""
        self.inventory = ObservedInventory()
        self.last_wallet = None
        self._last_pool_observation = None
        self.journal.reset_observations()
        self.rewards.reset()
        self.stock_scan_id = None
        self.settlement_seen = False
        self.settlement_result = None

    def _start_run(self, evidence, run_id):
        manifest = dict(run_id=run_id, session_id=self.session_id, pid=os.getpid(), started_at=timestamp(),
                        record_count=0, full_run_start_observed=False, awaiting_start=True, language=self.language)
        if self.upload:
            manifest["research_upload"] = self.upload.consent_for_run(run_id)
        self.journal.open_run(manifest)
        record_id = self.emit("exploration_start", full_run_start_observed=False,
                  resumed=False, boundary_evidence=evidence, start_status="awaiting_entry", **self.run_metadata,
                  original_preset=self.preset, target_vector=self.target_vector,
                  **self.owned_fields())
        self.journal.record_start_attempt(record_id)

    @contextmanager
    def defer_finish(self):
        """Let nested callbacks stop immediately, then persist the outer outcome."""
        with self.lock:
            self._finish_holds += 1
        try:
            yield
        finally:
            with self.lock:
                self._finish_holds -= 1
                pending = self._deferred_finish if not self._finish_holds else None
                if pending is not None:
                    self._deferred_finish = None
            if pending is not None:
                self.finish_run(**pending)

    def _retry_archives(self):
        with self.lock:
            self.research_store.retry_closed_runs()

    def finish_at_boundary(self, reason, *, task_status=None):
        self._retry_archives()
        self.finish_run("settlement_saved" if self.settlement_seen else reason,
                        completion_observed=self.settlement_seen, settlement=self.settlement_result,
                        task_status=task_status)

    def finish_run(self, reason, *, completion_observed, settlement=None, task_status=None):
        with self.lock:
            if self._finish_holds:
                if self._deferred_finish is None:
                    self._deferred_finish = dict(reason=reason, completion_observed=completion_observed,
                                                 settlement=settlement, task_status=task_status)
                return
            if not self.enabled or not self.run:
                return
            pending_selection = self.rewards.selection_snapshot()
            if pending_selection:
                self.inventory.uncertain("take_not_confirmed", offer_id=pending_selection["offer_id"])
            final_inventory = self.owned_fields()
            final_inventory["final_owned"] = final_inventory.pop("owned")
            terminal = {"task_status": task_status} if task_status is not None else {}
            end_record = self.emit("exploration_end", completion_observed=completion_observed, reason=reason,
                      **final_inventory,
                      settlement=settlement,
                      pending_selection=snapshot(pending_selection),
                      full_run_start_observed=self.run["full_run_start_observed"], **terminal)
            ready = self.research_store.close_run(self.journal, end_record, ended_at=timestamp(), reason=reason,
                    completion_observed=completion_observed, owned_history_complete=self.inventory.complete,
                    target_vector_complete=self.target_vector is not None, preset_id=self.preset_id, **terminal)
            self.rewards.clear_active()
        if ready and self.upload:
            self.upload.finish_run(ready)

    def recover_interrupted(self):
        with self.lock:
            self.research_store.recover_interrupted(self.session_id)

    def prepare_offer(self, data):
        if not self.recording:
            return
        read = self.reads.current
        source_raw = data.params.potential_source
        return self.rewards.prepare_offer(source_raw, data.reward_source, read.links.get("operation_id") if read else None)

    def observe_offer(self, data, read):
        if not self.recording:
            return
        offer_id = self.prepare_offer(data)["offer_id"]
        candidates = reward_candidates(data, read)
        observed = self.rewards.observe_offer(candidates, data, inventory=self.inventory)
        if observed.record is not None:
            self.emit(observed.event_type, **observed.record)
        return offer_id

    def cache_selection(self, potential, offer_id, operation_id):
        if not self.recording:
            return
        self.rewards.cache_selection(potential.index, offer_id, operation_id)

    def selection_confirmed(self, evidence):
        if not self.recording:
            return
        selection = self.rewards.begin_selection_confirmation()
        if not selection:
            return
        record_id = uuid.uuid4().hex
        selection["selection_observation_complete"] = self.inventory.confirm(selection["selected"], record_id)
        written_id = self.emit("selection_ui_transition_observed", **selection,
                               record_id=record_id,
                               operation_confirmed=True, confirmation_basis=evidence,
                               owned_complete=self.inventory.complete, owned_issues=list(self.inventory.issues))
        self.rewards.complete_selection(written_id)

    def take_unresolved(self):
        selection = self.rewards.selection_snapshot() or {}
        self.emit("potential_take_unresolved", reason="take_transition_unconfirmed", operation_confirmed=False,
                  **{key: selection.get(key) for key in ("offer_id", "operation_id", "reward_chain_id")})

    def refresh_succeeded(self, offer_id, operation_id):
        if not self.recording:
            return
        return self.rewards.refresh(offer_id, operation_id)

    def model_decision(self, decision, *, decision_index, pool_observation):
        # Ordinary model decisions are compacted away. Link the preceding forecast
        # to its run and offer before the unchanged-pool shortcut below.
        run = self.run
        if run and self.recording:
            action = decision["action_record"]
            offer_id = self.rewards.active_offer_id if action["kind"] in ("SELECT", "REROLL") else None
            self.logger.debug("[神经网络决策] run_id=%s decision_index=%d offer_id=%s action=%s index=%d",
                              run["run_id"], decision_index, offer_id or "-", action["kind"], action["index"])
        self.emit("model_decision", **decision, decision_index=decision_index)
        observation = dict(pool_identity_observation=pool_observation, **self.inventory.owned_history_fields())
        if observation == self._last_pool_observation:
            return
        first = self._last_pool_observation is None
        self._last_pool_observation = snapshot(observation)
        self.emit("pool_observed", **observation,
                  offer_id=self.rewards.active_offer_id,
                  event_id=self.rewards.event_context().get("event_id"),
                  stock_scan_id=self.stock_scan_id,
                  **({"initial_order_evidence": self._initial_pool_order_evidence} if first else {}))

    def event_record_context(self):
        return self.rewards.event_context()

    def event_menu(self, observation):
        if not self.recording or observation is None:
            return
        if observation.get("reobserved") or self.rewards.observe_event_menu(observation):
            event_type = "event_menu_reobserved" if observation.get("reobserved") else "event_menu_observed"
            self.emit(event_type, **{key: value for key, value in observation.items()
                                     if key not in {"repeated", "reobserved"}})

    def event_choice(self, selection, *, observed_coins=None):
        if not self.recording or selection is None:
            return None
        wallet_before = snapshot(self.last_wallet) if observed_coins is not None else None
        return self.rewards.record_event_choice(selection, wallet_before, self.emit)

    def event_clicked(self, event, evidence):
        if not self.recording or event is None:
            return
        self.rewards.record_event_click(event, evidence, self.emit)
