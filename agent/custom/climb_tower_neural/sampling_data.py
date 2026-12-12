"""Run-scoped game observations and confirmed actions for state-space research."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import uuid

from .potential_catalogue import PotentialNameIndex
from .research_compaction import compact_preset, snapshot
from .research_journal import ObservationWriteError, ResearchJournal, timestamp
from .research_store import ResearchStore
from .sampling_evidence import ObservedInventory, ReadCapture
from .sampling_rewards import SamplingRewards, reward_candidates
from .session import RunSession


class SamplingCollector:
    def __init__(self, app_dir, logger, *, session=None):
        self.app_dir, self.logger = Path(app_dir), logger
        self.session = session if session is not None else RunSession()
        config = self.app_dir / "agent/agent_config/tower_sampling.json"
        try:
            self.config = json.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
            if not isinstance(self.config, dict):
                raise ValueError("Sampling config must be a JSON object")
        except (OSError, ValueError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_config_load_failed", {"error": str(error)})
            self.config = {"enabled": False}
        self.enabled = self.config.get("enabled", True)
        self._loaded = False
        self.directory = self.app_dir / "debug/tower_sampling"
        self.journal = ResearchJournal(self.directory, logger, app_dir=self.app_dir)
        self.research_store = ResearchStore(self.directory, logger)
        self.session_id = uuid.uuid4().hex
        self.task_id = None
        self.lock = self.journal.lock
        self.reads = ReadCapture(self.session, lambda: self.enabled and self.run_confirmed)
        self.inventory = ObservedInventory()
        self.last_wallet = None
        self._last_pool_observation = None
        self._initial_pool_order_evidence = []
        self.preset = None
        self.preset_id = None
        self.target_vector = None
        self._potential_names = None
        self._known_name_fallback = False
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
            if self.enabled and self.run_confirmed:
                # Field inventory read inside a dialogue action can precede its click.
                if ((event_type == "note_source_started" and payload.get("source_type") == "battle"
                     and payload.get("floor_complete"))
                        or (event_type == "note_inventory_observed" and payload.get("page") == "field"
                            and payload.get("complete") and (self.session.event_snapshot() or {}).get("clicked"))):
                    self.rewards.close_event_reward()
                return self.emit(event_type, **payload)

    def shop_entered(self, node_name):
        with self.lock:
            if self.enabled and self.run_confirmed:
                self.rewards.close_event_reward()
                return self.emit("lifecycle_observed", lifecycle_type="shop_entry", node_name=node_name)

    def loaded(self):
        if not self.enabled:
            return
        try:
            self.recover_interrupted()
            self.logger.debug("Tower game recording enabled")
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            self.enabled = False
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_initialize_failed", {"error": str(error)})

    def emit(self, event_type, *, record_id=None, **payload):
        if not self.enabled:
            return
        try:
            with self.lock:
                try:
                    written = self.journal.append_observation(event_type, payload, record_id=record_id,
                        session_id=self.session_id, task_id=self.task_id, language=self.language,
                        preset_id=self.preset_id, target_vector_complete=self.target_vector is not None)
                except ObservationWriteError as error:
                    if error.gap_start is not None:
                        self.inventory.uncertain("journal_record_missing",
                                                 from_sequence=error.gap_start)
                    raise
                try:
                    if written is not None and event_type == "task_end" and not self.run:
                        self.research_store.release_session(self.session_id)
                except (OSError, TypeError, ValueError, sqlite3.Error) as error:
                    self.logger.error("$agent.custom.action.climb_tower_neural.sampling_database_failed", {"error": str(error)})
                return written
        except (OSError, TypeError, ValueError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_record_failed", {"error": str(error)})

    def record_wallet(self, observation, *, native_reco_id=None):
        """Record the UI's final wallet reading without interpreting its OCR again."""
        if not self.enabled or not self.run_confirmed:
            return
        read = self.reads.current
        fields = dict(read_kind=read.kind, **read.links) if read else {}
        fields.update(observation)
        observation_id = fields.pop("observation_id")
        fields["preceding_event_id"] = self.rewards.event_context().get("event_id")
        recognition = read.recognition_by_id(native_reco_id) if read else None
        wallet_id = self.emit("wallet_observed", record_id=observation_id, **fields)
        self.last_wallet = dict(fields, record_id=wallet_id,
            recognition_record_id=recognition["record_id"] if recognition else None)
        return wallet_id

    def owned_fields(self):
        return self.inventory.fields()

    def begin_task(self, language, strategy, *, concerto_weight=0.0, model_id=None, recording_enabled=None):
        self._retry_archives()
        close_before_settings = recording_enabled is None or self.enabled
        if close_before_settings:
            self._finish_boundary_run("task_restarted")
        if recording_enabled is not None:
            self.enabled = recording_enabled
            if self.enabled and not self._loaded:
                self.loaded()
                self._loaded = self.enabled
            # Preserve the restart retry after recorder initialization.
            self._retry_archives()
            if not close_before_settings:
                self._finish_boundary_run("task_restarted")
        self._reset_run_observations()
        if not self.enabled:
            return
        if self.upload:
            self.upload.set_consent(False)
        try:
            self.research_store.release_session(self.session_id)
        except (OSError, TypeError, ValueError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_journal_cleanup_failed", {"error": str(error)})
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
        self._potential_names = None
        self._known_name_fallback = False
        self._initial_pool_order_evidence = []
        self.emit("task_start", strategy=strategy, observation_policy="stable_pages_only_v1")

    def bind_preset(self, preset, name_index: PotentialNameIndex | None = None):
        if not self.enabled or not self.run_confirmed:
            return
        self.preset = compact_preset(snapshot(preset))
        self._potential_names = name_index if name_index is not None else PotentialNameIndex(preset)
        self._known_name_fallback = name_index is not None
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
        if not self.ensure_run():
            return
        self.inventory.initialize_bag_inventory(preset["initial_inventory"])
        self.emit("bag_inventory_observed", original_bag_party=[
            {key: member[key] for key in ("role", "obtained_count") if key in member}
            for member in preset.get("bag_party", [])],
            source="visible_bag_inventory", **self.owned_fields())

    @property
    def run_confirmed(self):
        return self.journal.run_confirmed

    @property
    def start_pending(self):
        return bool(self.run and self.run.get("awaiting_start"))

    def start_intent(self, node, run_id):
        with self.lock:
            self._reset_run_observations()
            if self.enabled:
                self._start_run(node, run_id)
            return run_id

    def confirm_start(self, evidence):
        """Confirm only the pending new run at its first successful entry anchor."""
        with self.lock:
            if not self.start_pending:
                return False
            self.journal.confirm_start()
            self.inventory = ObservedInventory(full_start=True)
            record_id = self.emit("exploration_start_confirmed", full_run_start_observed=True,
                boundary_evidence=evidence, start_attempt_record_id=self.run.get("start_attempt_record_id"),
                **self.owned_fields())
            self.journal.record_start_confirmation(record_id)
            return True

    def ensure_run(self):
        """Only an explicit new-game click creates a run; callbacks cannot attach."""
        return self.run["run_id"] if self.enabled and self.run_confirmed and self.run else None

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
        manifest = dict(run_id=run_id, session_id=self.session_id,
                        pid=os.getpid(), started_at=timestamp(), record_count=0,
                        full_run_start_observed=False, awaiting_start=True, language=self.language)
        if self.upload:
            manifest["research_upload"] = self.upload.consent_for_run(run_id)
        self.journal.open_run(manifest)
        record_id = self.emit("exploration_start", full_run_start_observed=False,
                  observation_policy="stable_pages_only_v1",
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
        self._finish_boundary_run(reason, task_status=task_status)

    def _finish_boundary_run(self, reason, *, task_status=None):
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
                      last_wallet_observation_id=(self.last_wallet or {}).get("record_id"),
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
        if not self.ensure_run():
            return
        read = self.reads.current
        source_raw = data.params.potential_source
        source = ("core" if data.core_potential else "level_up" if data.level_upped
                  else source_raw if source_raw != "default" else "unknown")
        return self.rewards.prepare_offer(source_raw, source, read.links.get("operation_id") if read else None)

    def observe_offer(self, data, read=None):
        if not self.ensure_run():
            return
        offer_id = self.prepare_offer(data)["offer_id"]
        read = read if read is not None else self.reads.new("potential_page", offer_id=offer_id)
        candidates = reward_candidates(data, read, self.language, self._potential_names,
                                       known_fallback=self._known_name_fallback)
        observed = self.rewards.observe_offer(candidates, data, inventory=self.inventory)
        if observed.record is not None:
            self.emit(observed.event_type, **observed.record)
        return offer_id

    def cache_selection(self, potential, offer_id, operation_id):
        if not self.enabled or not self.run_confirmed:
            return
        self.rewards.cache_selection(potential.index, offer_id, operation_id)

    def selection_confirmed(self, evidence):
        if not self.enabled or not self.run_confirmed:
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

    def refresh_succeeded(self, offer_id, operation_id):
        if not self.enabled or not self.run_confirmed:
            return
        return self.rewards.refresh(offer_id, operation_id)

    def model_decision(self, decision, *, decision_index, pool_observation):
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
        if not self.enabled or not self.run_confirmed or observation is None:
            return
        if observation.get("reobserved") or self.rewards.observe_event_menu(observation):
            event_type = "event_menu_reobserved" if observation.get("reobserved") else "event_menu_observed"
            self.emit(event_type, **{key: value for key, value in observation.items()
                                     if key not in {"repeated", "reobserved"}})

    def event_choice(self, selection, *, observed_coins=None):
        if not self.enabled or not self.run_confirmed or selection is None:
            return None
        wallet_before = snapshot(self.last_wallet) if observed_coins is not None else None
        return self.rewards.record_event_choice(selection, wallet_before, self.emit)

    def event_clicked(self, event, evidence):
        if not self.enabled or not self.run_confirmed or event is None:
            return
        self.rewards.record_event_click(event, evidence, self.emit)
