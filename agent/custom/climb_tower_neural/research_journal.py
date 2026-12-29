"""Live research journals, run manifests, and recovered end records."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from threading import RLock
from types import MappingProxyType
import uuid

from .research_compaction import compact_journal_record, observation_signature, snapshot
from .research_database import DATABASE_FILE
from .sampling_journal import (JournalRollbackError, append_json_record, preserve_open_run_marker,
                               repair_journal, rollback, run_journal_path, session_journal_path)


VERSION = "maa-run-observations-20261115.1"
SCHEMA_VERSION = 4
_RUN_BOUNDARIES = {"task_start", "task_end", "exploration_start", "exploration_start_confirmed", "exploration_end"}
_REPEATABLE_READS = {"note_inventory_observed", "note_inventory_skipped"}
_LINK_FIELDS = {"session_id", "task_id", "run_id", "exploration_id", "sequence", "run_sequence"}


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class ObservationWriteError(OSError):
    def __init__(self, error, gap):
        super().__init__(str(error))
        self.gap_start = gap["affected_from_sequence"] if gap else None


@dataclass(frozen=True)
class ClosedRun:
    manifest: dict
    terminal_record_id: str | None


class ResearchJournal:
    def __init__(self, directory, logger, *, app_dir):
        self.directory = Path(directory)
        self._local_paths = tuple(
            (prefix, alias)
            for path, alias in ((app_dir, "$APP"), (Path.home(), "$USER"))
            for prefix in (str(path), path.as_posix())
        )
        self.logger = logger
        self.lock = RLock()
        self._rollback = {}
        self._sequence = 0
        self._run = None
        self._pending_gap = None
        self._observations = {}

    @property
    def active_run(self):
        return MappingProxyType(self._run) if self._run is not None else None

    @property
    def run_confirmed(self):
        return bool(self._run and self._run.get("full_run_start_observed"))

    def reset_observations(self):
        self._observations.clear()

    def open_run(self, manifest):
        self._pending_gap = None
        self._run = dict(manifest)
        preserve_open_run_marker(self.directory, self._run, self.logger)

    def record_start_attempt(self, record_id):
        self._run["start_attempt_record_id"] = record_id

    def confirm_start(self):
        self._run.update(full_run_start_observed=True, awaiting_start=False)

    def record_start_confirmation(self, record_id):
        self._run["start_confirmation_record_id"] = record_id
        preserve_open_run_marker(self.directory, self._run, self.logger)

    def _redact_local_paths(self, value):
        if isinstance(value, str):
            for prefix, alias in self._local_paths:
                value = value.replace(prefix, alias)
            return value
        if isinstance(value, dict):
            return {key: self._redact_local_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact_local_paths(item) for item in value]
        return value

    def append_observation(self, event_type, payload, *, record_id, session_id, task_id,
                           language, preset_id, target_vector_complete):
        """Persist a semantic record and preserve any missing interval."""
        with self.lock:
            if not self.run_confirmed and event_type not in _RUN_BOUNDARIES:
                return
            payload = compact_journal_record(event_type, payload)
            if payload is None:
                return
            signature = None
            if event_type in _REPEATABLE_READS:
                key = event_type, payload.get("page")
                signature = observation_signature(payload)
                previous = self._observations.get(key)
                if previous and signature == previous[0] and not self._pending_gap:
                    return previous[1]
            run = self._run
            run_id = run["run_id"] if run else None
            run_sequence = run["record_count"] + 1 if run else None
            row = dict(schema_version=SCHEMA_VERSION, collector_version=VERSION, event_type=event_type,
                       record_type=event_type, timestamp=timestamp(), record_id=record_id or uuid.uuid4().hex,
                       session_id=session_id, task_id=task_id, run_id=run_id, exploration_id=run_id,
                       sequence=self._sequence + 1, run_sequence=run_sequence, lang_type=language,
                       observer="maa_local_UI_and_cached_OCR", server_confirmed=False, preset_id=preset_id,
                       target_vector_complete=target_vector_complete)
            row.update((key, value) for key, value in payload.items() if key not in _LINK_FIELDS)
            self._sequence = row["sequence"]
            if run:
                run.update(record_count=run_sequence, last_sequence=self._sequence)
            path = run_journal_path(self.directory, run_id) if run else session_journal_path(self.directory, session_id)
            self._append_observation(path, row, run)
            if signature is not None:
                self._observations[key] = signature, row["record_id"]
            return row["record_id"]

    def _append_observation(self, path, row, run):
        row = self._redact_local_paths(snapshot(row))
        if self._pending_gap:
            row["journal_gap"] = self._pending_gap
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path in self._rollback:
                rollback(path, self._rollback[path])
                self._rollback.pop(path)
            append_json_record(path, row)
        except OSError as error:
            if isinstance(error, JournalRollbackError):
                self._rollback[path] = error.offset
            if run:
                gap = run.setdefault("journal_gap", dict(
                    affected_from_sequence=row["sequence"],
                    affected_from_run_sequence=row["run_sequence"], missing_record_count=0))
                gap.update(affected_through_missing_sequence=row["sequence"],
                           affected_through_missing_run_sequence=row["run_sequence"],
                           missing_record_count=gap["missing_record_count"] + 1)
                run["journal_integrity_complete"] = False
                self._pending_gap = dict(gap)
                preserve_open_run_marker(self.directory, run, self.logger)
            raise ObservationWriteError(error, self._pending_gap if run else None) from error
        self._pending_gap = None

    @contextmanager
    def closing_run(self, terminal_record_id, *, ended_at, reason, completion_observed,
                    owned_history_complete, target_vector_complete, preset_id, task_status=None):
        """Keep the active run open until its archive attempt completes."""
        run = self._run
        manifest = dict(run, ended_at=ended_at, reason=reason, completion_observed=completion_observed,
                        complete=(run["full_run_start_observed"] and completion_observed
                                  and run.get("journal_integrity_complete", True)),
                        owned_history_complete=owned_history_complete,
                        target_vector_complete=target_vector_complete, preset_id=preset_id,
                        research_database=DATABASE_FILE, collector_version=VERSION)
        if task_status is not None:
            manifest["task_status"] = task_status
        yield ClosedRun(manifest, terminal_record_id)
        self._run = None
        self._pending_gap = None


def restore_end_record(path, manifest):
    """Repair a stopped run's journal and reconstruct its terminal boundary."""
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
        closed_at = manifest.get("ended_at") if not has_end else None
        boundary = last if has_end else manifest if closed_at else None
        if boundary is not None:
            completion = boundary.get("completion_observed", False)
            reason = boundary.get("reason")
        else:
            completion = settlement_save is not None
            reason = "settlement_saved" if completion else "process_ended_without_settlement"
        if not has_end:
            row = {key: last.get(key) for key in ("task_id", "lang_type", "preset_id",
                   "target_vector_complete", "target_vector")}
            row.update(schema_version=SCHEMA_VERSION, collector_version=VERSION,
                       event_type="exploration_end", record_type="exploration_end", record_id=uuid.uuid4().hex,
                       run_id=manifest["run_id"], exploration_id=manifest["run_id"],
                       session_id=manifest["session_id"],
                       sequence=max(last.get("sequence", 0), manifest.get("last_sequence", 0)) + 1,
                       run_sequence=max(last.get("run_sequence") or count, manifest["record_count"]) + 1,
                       timestamp=closed_at or datetime.now().astimezone().isoformat(),
                       reason=reason, observer="local_log_recovery",
                       completion_observed=completion,
                       full_run_start_observed=full_start,
                       completion_evidence_record_id=(settlement_save or {}).get("record_id") if completion else None,
                       boundary_recovered=True, server_confirmed=False)
            if closed_at and manifest.get("task_status") is not None:
                row["task_status"] = manifest["task_status"]
            if manifest.get("journal_gap"):
                row["journal_gap"] = manifest["journal_gap"]
    if not has_end:
        append_json_record(path, row)
    manifest.pop("data_file", None)
    manifest.update(research_database=DATABASE_FILE,
                    full_run_start_observed=full_start, awaiting_start=False,
                    start_confirmation_record_id=(start_confirmation or {}).get("record_id"),
                    complete=full_start and completion and manifest.get("journal_integrity_complete", True),
                    completion_observed=completion,
                    record_count=(last if has_end else row).get("run_sequence", count + (not has_end)),
                    target_vector_complete=last.get("target_vector_complete", False),
                    preset_id=last.get("preset_id"), collector_version=VERSION,
                    reason=reason, recovered_at=datetime.now().astimezone().isoformat(),
                    ended_at=closed_at or last.get("timestamp", manifest["started_at"]))
