"""Run-scoped game observations and confirmed actions for state-space research."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import uuid

def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")
def snapshot(value):
    if isinstance(value, Enum):
        return value.name
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return value.name
    if is_dataclass(value):
        return {f.name: snapshot(getattr(value, f.name)) for f in fields(value)
                if not f.name.startswith("_") and f.name not in SKIP_FIELDS}
    if isinstance(value, dict):
        return {str(k): snapshot(v) for k, v in value.items() if str(k) not in SKIP_FIELDS}
    if isinstance(value, (list, tuple)):
        return [snapshot(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: snapshot(v) for k, v in vars(value).items()
                if not k.startswith("_") and k not in SKIP_FIELDS}
    if hasattr(value, "__slots__"):
        return {k: snapshot(getattr(value, k)) for k in value.__slots__
                if not k.startswith("_") and k not in SKIP_FIELDS and hasattr(value, k)}
    return None
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if os.name != "nt" or error.winerror not in (5, 32) or attempt == 5:
                    raise
                # A reader or competing replacement briefly holds the Windows file.
                time.sleep(.01)
    finally:
        temporary.unlink(missing_ok=True)


def process_alive(pid):
    if pid == os.getpid():
        return True
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5  # An elevated, running Maa may deny access.
    try:
        code = ctypes.c_uint32()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel.CloseHandle(handle)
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

    def _safe(self, value):
        if isinstance(value, str):
            for path, replacement in ((self.app_dir, "$APP"), (Path.home(), "$USER")):
                value = value.replace(str(path), replacement).replace(path.as_posix(), replacement)
            return value
        if isinstance(value, dict):
            return {k: self._safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._safe(v) for v in value]
        return value
    def emit(self, event_type, *, record_id=None, **payload):
        if not self.enabled:
            return
        try:
            with self.lock:
                if not self.run_confirmed and event_type not in {
                        "task_start", "task_end", "exploration_start",
                        "exploration_start_confirmed", "exploration_end"}:
                    return
                # A potential-bearing event can instead roll a non-potential
                # outcome. Once a real scene boundary is seen, its next reward
                # must not be borrowed by a later battle page.
                # Field inventory reads inside the dialogue action precede its
                # click confirmation and do not end that event's reward chain.
                if ((event_type == "note_source_started" and payload.get("source_type") == "battle"
                     and payload.get("floor_complete"))
                        or (event_type == "note_inventory_observed" and payload.get("page") == "field"
                            and payload.get("complete") and self.event and self.event["clicked"])
                        or (event_type == "lifecycle_observed" and payload.get("lifecycle_type") == "shop_entry")):
                    self._clear_event_reward()
                if event_type not in {"task_start", "task_end"}:
                    header = {key: payload[key] for key in ("original_preset", "target_vector") if key in payload}
                    payload = compact_record(event_type, snapshot(payload))
                    if payload is None:
                        return
                    payload.update(header)
                key = event_type, payload.get("page")
                previous = self._observations.get(key)
                if previous and signature == previous["signature"] and not self._pending_journal_gap:
                    return previous["record_id"]
                sequence = self.sequence + 1
                run_id = self.run["run_id"] if self.run else None
                run_sequence = self.run["record_count"] + 1 if self.run else None
                row = dict(schema_version=SCHEMA_VERSION, collector_version=VERSION, event_type=event_type,
                           record_type=event_type, timestamp=timestamp(), record_id=record_id or uuid.uuid4().hex,
                           session_id=self.session_id,
                           task_id=self.task_id, run_id=run_id, exploration_id=run_id,
                           sequence=sequence, run_sequence=run_sequence,
                           lang_type=self.language, observer="maa_local_UI_and_cached_OCR",
                           server_confirmed=False, preset_id=self.preset_id,
                           target_vector_complete=self.target_vector is not None)
                row.update(payload)
                row.update(session_id=self.session_id,
                           task_id=self.task_id, run_id=run_id, exploration_id=run_id,
                           sequence=sequence, run_sequence=run_sequence)
                folder = self.directory / ("runs" if run_id else "sessions")
                path = folder / f"{run_id or self.session_id}.jsonl"
                self.sequence = sequence
                if self.run:
                    self.run["record_count"] = run_sequence
                    self.run["last_sequence"] = sequence
                if self._pending_journal_gap:
                    row["journal_gap"] = self._pending_journal_gap
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    if path in self._journal_rollback:
                        rollback(path, self._journal_rollback[path])
                        self._journal_rollback.pop(path)
                    data = (json.dumps(self._safe(snapshot(row)), ensure_ascii=False) + "\n").encode("utf-8")
                    append_record(path, data)
                except OSError as error:
                    if isinstance(error, JournalRollbackError):
                        self._journal_rollback[path] = error.offset
                    if self.run:
                        gap = self.run.setdefault("journal_gap", dict(
                            affected_from_sequence=sequence, affected_from_run_sequence=run_sequence,
                            missing_record_count=0))
                        gap.update(affected_through_missing_sequence=sequence,
                                   affected_through_missing_run_sequence=run_sequence,
                                   missing_record_count=gap["missing_record_count"] + 1)
                        self.run["journal_integrity_complete"] = False
                        self.inventory.uncertain("journal_record_missing",
                                                 from_sequence=gap["affected_from_sequence"])
                        self._pending_journal_gap = dict(gap)
                        # Preserve the missing interval even if the process exits
                        # before a later successful record can carry it.
                        try:
                            write_json(self.directory / "queue" / f"{run_id}.open.json", self.run)
                        except OSError as marker_error:
                            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_marker_open_failed",
                                              {"error": str(marker_error)})
                    raise
                self._pending_journal_gap = None
                if signature is not None:
                    self._observations[key] = dict(signature=signature, record_id=row["record_id"], timestamp=row["timestamp"])
                try:
                    if not self.run and event_type == "task_end":
                        self.research_store.release_session(self.session_id)
                except (OSError, TypeError, ValueError, sqlite3.Error) as error:
                    self.logger.error("$agent.custom.action.climb_tower_neural.sampling_database_failed", {"error": str(error)})
                return row["record_id"]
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

    def _start_run(self, evidence):
        self._pending_journal_gap = None
        run_id = uuid.uuid4().hex
        if self.tracker:
            self.tracker.run_id = run_id
        self.run = dict(run_id=run_id, session_id=self.session_id,
                        pid=os.getpid(), started_at=timestamp(), record_count=0,
                        full_run_start_observed=False, awaiting_start=self.start_pending, language=self.language,
                        unresolved_candidate_count=0)
        if self.upload:
            self.run["research_upload"] = self.upload.consent_for_run(run_id)
    def _reset_run_observations(self):
        """Reset recording state; RunSession owns the runtime occurrences."""
        self.inventory = ObservedInventory()
        self.offer_index = 0
        self.last_wallet = None
        self._last_pool_observation = None
        self._observations.clear()
        self.reward = self.pending_selection = self.event = None
        self.journal.reset_observations()
        self.rewards.reset()
        self.stock_scan_id = None
        self.settlement_seen = False
        self.settlement_result = None
        try:
            write_json(self.directory / "queue" / f"{run_id}.open.json", self.run)
        except OSError as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_marker_open_failed", {"error": str(error)})
        self.run["start_attempt_record_id"] = self.emit("exploration_start", full_run_start_observed=self.run["full_run_start_observed"],

                  observation_policy="stable_pages_only_v1",
                  resumed=False, boundary_evidence=evidence, start_status="awaiting_entry",
                  resumed=False, boundary_evidence=evidence, start_status="awaiting_entry", **self.run_metadata,
                  original_preset=self.preset, target_vector=self.target_vector,
                  **self.owned_fields())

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

        with self.lock:
            for marker in tuple(self._pending_archives):
                self._try_recover_marker(marker)
    def finish_at_boundary(self, reason, *, task_status=None):
        self._finish_boundary_run(reason, task_status=task_status)
    def _finish_boundary_run(self, reason, *, task_status=None):
        self.finish_run("settlement_saved" if self.settlement_seen else reason,
                        task_status=task_status)

    def finish_run(self, reason, *, completion_observed, settlement=None, task_status=None):
        with self.lock:
            if self._finish_holds:
                if self._deferred_finish is None:
                    self._deferred_finish = dict(reason=reason, completion_observed=completion_observed,
                                                 settlement=settlement, task_status=task_status)
                return
        if not self.enabled or not self.run:
            self.run_confirmed = self.start_pending = False
            return
        ready = None
        with self.lock:
            if not self.run:
                return
            if self.pending_selection:
                self.inventory.uncertain("take_not_confirmed", offer_id=self.pending_selection["offer_id"])
            final_inventory = self.owned_fields()
            final_inventory["final_owned"] = final_inventory.pop("owned")
            terminal = {"task_status": task_status} if task_status is not None else {}
            end_record = self.emit("exploration_end", completion_observed=completion_observed, reason=reason,
                      **final_inventory,
                      settlement=settlement,
                      last_wallet_observation_id=(self.last_wallet or {}).get("record_id"),
                      pending_selection=snapshot(self.pending_selection),
            manifest = dict(self.run, ended_at=timestamp(), reason=reason,
                            completion_observed=completion_observed,
                            complete=(self.run["full_run_start_observed"] and completion_observed
                                      and self.run.get("journal_integrity_complete", True)),
                            owned_history_complete=self.inventory.complete,
                            target_vector_complete=self.target_vector is not None, preset_id=self.preset_id,
                            research_database=DATABASE_FILE, collector_version=VERSION)
            marker = self.directory / "queue" / f"{self.run['run_id']}.open.json"
            if end_record:
                try:
                    path = self.directory / "runs" / f"{self.run['run_id']}.jsonl"
                    self.research_store.checkpoint(path)
                    ready = self._release_run(path, manifest)
                except (OSError, TypeError, ValueError, sqlite3.Error) as error:
                    self._pending_archives.add(marker)
                    self.logger.error("$agent.custom.action.climb_tower_neural.sampling_finalize_failed", {"error": str(error)})
            self.run = None
            self.run_confirmed = False
            self._pending_journal_gap = None
            self.start_pending = False
            self.reward = self.pending_selection = self.event = None
                      full_run_start_observed=self.run["full_run_start_observed"], **terminal)
            ready = self.research_store.close_run(self.journal, end_record, ended_at=timestamp(), reason=reason,
                    completion_observed=completion_observed, owned_history_complete=self.inventory.complete,
                    target_vector_complete=self.target_vector is not None, preset_id=self.preset_id, **terminal)
        if ready and self.upload:
            self.upload.finish_run(ready)

    def _release_run(self, path, manifest):
        ready = self.directory / "queue" / f"{manifest['run_id']}.ready.json"
        authorized = valid_upload_consent(manifest)
        if authorized and not ready.exists():
            # Publish once, only after the database commit. The worker may pick it up immediately.
            write_json(ready, {key: manifest[key] for key in ("run_id", "session_id", "pid",
                                                              "research_database", "research_upload")})
        self.research_store.release_run(path)
        return ready if authorized else None

    def recover_interrupted(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        # A separate database serializes recovery through journal cleanup without
        # holding the research database's writer lock. Closing releases it on exit.
        with closing(sqlite3.connect(self.directory / ".recovery.lock", timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                return
            with self.lock:
                self._recover_interrupted()

    def _recover_interrupted(self):
        sessions = set()
        for marker in (self.directory / "queue").glob("*.open.json"):
            session = self._try_recover_marker(marker)
            if session and session != self.session_id:
                sessions.add(session)
        # A process can exit after committing its last run but before task_end.
        for folder, pattern in (("queue", "*.ready.json"), ("sent", "*.json")):
            for marker in (self.directory / folder).glob(pattern):
                try:
                    manifest = json.loads(marker.read_text(encoding="utf-8"))
                    session = manifest.get("session_id")
                    if (manifest.get("research_database") and session
                            and (self.directory / "sessions" / f"{session}.jsonl").exists()
                            and not process_alive(manifest["pid"])):
                        sessions.add(session)
                except FileNotFoundError:
                    continue
                except (OSError, KeyError, TypeError, ValueError) as error:
                    self.logger.error("$agent.custom.action.climb_tower_neural.sampling_recovery_failed", {"marker": marker.name, "error": str(error)})
        for session in sessions:
            try:
                self.research_store.release_session(session)
            except (OSError, TypeError, ValueError) as error:
                self.logger.error("$agent.custom.action.climb_tower_neural.sampling_journal_cleanup_failed", {"error": str(error)})

    def _try_recover_marker(self, marker):
        try:
            session = self._recover_marker(marker)
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_recovery_failed", {"marker": marker.name, "error": str(error)})
        else:
            self._pending_archives.discard(marker)
            return session

    def _recover_marker(self, marker):
        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        run_id = manifest["run_id"]
        if uuid.UUID(run_id).hex != run_id or marker.name != f"{run_id}.open.json":
            raise ValueError("Invalid sampling run ID")
        # Only this collector can retry its own closed runs while its PID is alive.
        if marker not in self._pending_archives and process_alive(manifest["pid"]):
            return
        path = self.directory / "runs" / f"{manifest['run_id']}.jsonl"
        status = self.research_store.run_status(run_id)
        if status and status != "open":
            # A previous recovery may have committed before cleanup was interrupted.
            manifest["research_database"] = DATABASE_FILE
            self._release_run(path, manifest)
            return manifest["session_id"]
        if not path.exists():
            if status:
                raise ValueError("Missing journal for a checkpointed sampling run")
            # The open marker is written before the first observation.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)
        count, last, settlement_save, start_confirmation = 0, {}, None, None
        damage = repair_journal(path)
        if damage:
            manifest["journal_integrity_complete"] = False
        with path.open("rb+") as stream:
            for line in stream:
                last = json.loads(line)
                count += 1
                if (last.get("event_type") == "lifecycle_observed"
                        and last.get("lifecycle_type") == "settlement_save"):
                    settlement_save = last
                if (last.get("event_type") == "exploration_start_confirmed"
                        and last.get("full_run_start_observed") is True):
                    start_confirmation = last
            has_end = last.get("event_type") == "exploration_end"
            full_start = bool(manifest["full_run_start_observed"] or start_confirmation)
            if not has_end:
                row = {key: last.get(key) for key in ("task_id", "lang_type", "preset_id",
                       "target_vector_complete", "target_vector")}
                row.update(schema_version=SCHEMA_VERSION, collector_version=VERSION,
                           event_type="exploration_end", record_type="exploration_end", record_id=uuid.uuid4().hex,
                           run_id=manifest["run_id"], exploration_id=manifest["run_id"],
                           session_id=manifest["session_id"],
                           sequence=max(last.get("sequence", 0), manifest.get("last_sequence", 0)) + 1,
                           run_sequence=max(last.get("run_sequence") or count, manifest["record_count"]) + 1,
                           completion_observed=completion,
                           full_run_start_observed=full_start,
                           boundary_recovered=True, server_confirmed=False)
                if manifest.get("journal_gap"):
                    row["journal_gap"] = manifest["journal_gap"]
        if not has_end:
            append_record(path, (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        manifest.pop("data_file", None)
        manifest.update(research_database=DATABASE_FILE,
                        full_run_start_observed=full_start, awaiting_start=False,
                        start_confirmation_record_id=(start_confirmation or {}).get("record_id"),
                        complete=full_start and completion and manifest.get("journal_integrity_complete", True),
                        completion_observed=completion,
                        record_count=(last if has_end else row).get("run_sequence", count + (not has_end)),
                        target_vector_complete=last.get("target_vector_complete", False),
                        preset_id=last.get("preset_id"), collector_version=VERSION,
                        reason=reason, recovered_at=timestamp(),
        self.research_store.checkpoint(path)
        self._release_run(path, manifest)
        return manifest["session_id"]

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
