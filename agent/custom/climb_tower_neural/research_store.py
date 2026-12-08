"""Commit research archives and recover stopped writers' journals."""
from contextlib import closing
import ctypes
import json
from pathlib import Path
import sqlite3
import uuid

from .research_data import build_payload
from .research_database import DATABASE_FILE, insert_compact_payload
from .research_journal import restore_end_record
from .sampling_journal import (BAD_BYTES_SUFFIX, DAMAGE_SUFFIX, open_run_marker, preserve_open_run_marker, process_alive,
                               run_journal_path, session_journal_path, write_json)


CONSENT_SOURCE = "task.attach.research_upload"


def valid_upload_consent(manifest, policy_version=None):
    consent = manifest.get("research_upload", {})
    return (isinstance(consent, dict) and consent.get("enabled") is True
            and consent.get("source") == CONSENT_SOURCE
            and bool(consent.get("policy_version"))
            and (policy_version is None or consent["policy_version"] == policy_version)
            and bool(consent.get("granted_at"))
            and consent.get("run_id") == manifest.get("run_id"))


def recycle_file(path):
    """Move a committed journal to Windows' Recycle Bin without showing UI."""
    path = Path(path)
    if not path.exists():
        return

    class FileOperation(ctypes.Structure):
        _fields_ = [("hwnd", ctypes.c_void_p), ("operation", ctypes.c_uint),
                    ("source", ctypes.c_wchar_p), ("destination", ctypes.c_wchar_p),
                    ("flags", ctypes.c_ushort), ("aborted", ctypes.c_int),
                    ("mappings", ctypes.c_void_p), ("progress", ctypes.c_wchar_p)]

    operation = FileOperation(operation=3, source=str(path.resolve()) + "\0\0",
                              flags=0x0040 | 0x0010 | 0x0004 | 0x0400)
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.aborted:
        raise OSError(result, f"Could not recycle committed journal: {path.name}")


class ResearchStore:
    def __init__(self, directory, logger):
        self.directory = Path(directory)
        self.database_path = self.directory / DATABASE_FILE
        self.logger = logger
        self._pending_archives = set()

    def close_run(self, journal, terminal_record_id, **terminal):
        with journal.closing_run(terminal_record_id, **terminal) as closed:
            manifest = closed.manifest
            run_id = manifest["run_id"]
            marker = open_run_marker(self.directory, run_id)
            if closed.terminal_record_id is None:
                # Retry only when the durable marker proves this writer closed the run.
                if preserve_open_run_marker(self.directory, manifest, self.logger):
                    self._pending_archives.add(marker)
                return
            path = run_journal_path(self.directory, run_id)
            try:
                self.checkpoint(path)
                return self.finalize_run(path, manifest)
            except (OSError, TypeError, ValueError, sqlite3.Error) as error:
                # This writer can retry a durable end record at the next boundary.
                self._pending_archives.add(marker)
                self.logger.error("$agent.custom.action.climb_tower_neural.sampling_finalize_failed",
                                  {"error": str(error)})

    def retry_closed_runs(self):
        for marker in tuple(self._pending_archives):
            self.try_recover_marker(marker)

    def recover_interrupted(self, session_id):
        """Own the recovery lock from journal repair through committed cleanup."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.directory / ".recovery.lock", timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                return
            sessions = set()
            for marker in (self.directory / "queue").glob("*.open.json"):
                session = self.try_recover_marker(marker)
                if session and session != session_id:
                    sessions.add(session)
            for folder, pattern in (("queue", "*.ready.json"), ("sent", "*.json")):
                for marker in (self.directory / folder).glob(pattern):
                    try:
                        manifest = json.loads(marker.read_text(encoding="utf-8"))
                        session = manifest.get("session_id")
                        if (manifest.get("research_database") and session
                                and session_journal_path(self.directory, session).exists()
                                and not process_alive(manifest["pid"])):
                            sessions.add(session)
                    except FileNotFoundError:
                        continue
                    except (OSError, KeyError, TypeError, ValueError) as error:
                        self.logger.error("$agent.custom.action.climb_tower_neural.sampling_recovery_failed",
                                          {"marker": marker.name, "error": str(error)})
            for session in sessions:
                try:
                    self.release_session(session)
                except (OSError, TypeError, ValueError) as error:
                    self.logger.error("$agent.custom.action.climb_tower_neural.sampling_journal_cleanup_failed",
                                      {"error": str(error)})

    def try_recover_marker(self, marker):
        try:
            session = self.recover_run(marker, allow_live=marker in self._pending_archives)
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.sampling_recovery_failed",
                              {"marker": marker.name, "error": str(error)})
        else:
            self._pending_archives.discard(marker)
            return session

    def run_status(self, run_id):
        """Distinguish a committed final archive from an active checkpoint."""
        if not self.database_path.exists():
            return None
        with closing(sqlite3.connect(self.database_path)) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='runs' AND type='table'").fetchone():
                return None
            row = connection.execute("SELECT lifecycle_status FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return row[0] if row else None

    def checkpoint(self, run_path):
        """Commit state-space observations and quality together."""
        path = Path(run_path)
        insert_compact_payload(self.database_path, build_payload(path))

    def release_run(self, run_path):
        """Recycle an open marker and its journal once the run is committed."""
        path = Path(run_path)
        recycle_file(path)
        recycle_file(path.with_suffix(".interrupted-tail"))
        recycle_file(path.with_suffix(BAD_BYTES_SUFFIX))
        recycle_file(path.with_suffix(DAMAGE_SUFFIX))
        recycle_file(open_run_marker(self.directory, path.stem))

    def release_session(self, session_id):
        """Keep one task's preset evidence available to all its consecutive runs."""
        for marker in (self.directory / "queue").glob("*.open.json"):
            try:
                manifest = json.loads(marker.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue  # Another instance finished this run during the scan.
            if manifest.get("session_id") == session_id:
                return
        recycle_file(session_journal_path(self.directory, session_id))

    def finalize_run(self, path, manifest):
        ready = self.directory / "queue" / f"{manifest['run_id']}.ready.json"
        authorized = valid_upload_consent(manifest)
        if authorized and not ready.exists():
            # Publish once, only after the database commit. The worker may pick it up immediately.
            write_json(ready, {key: manifest[key] for key in ("run_id", "session_id", "pid",
                                                              "research_database", "research_upload")})
        self.release_run(path)
        return ready if authorized else None

    def recover_run(self, marker, *, allow_live):
        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        run_id = manifest["run_id"]
        if uuid.UUID(run_id).hex != run_id or marker.name != f"{run_id}.open.json":
            raise ValueError("Invalid sampling run ID")
        # Only this collector can retry its own closed runs while its PID is alive.
        if not allow_live and process_alive(manifest["pid"]):
            return
        path = run_journal_path(self.directory, run_id)
        status = self.run_status(run_id)
        if status and status != "open":
            # A previous recovery may have committed before cleanup was interrupted.
            manifest["research_database"] = DATABASE_FILE
            self.finalize_run(path, manifest)
            return manifest["session_id"]
        if not path.exists():
            if status:
                raise ValueError("Missing journal for a checkpointed sampling run")
            # The open marker is written before the first observation.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)
        restore_end_record(path, manifest)
        self.checkpoint(path)
        self.finalize_run(path, manifest)
        return manifest["session_id"]
