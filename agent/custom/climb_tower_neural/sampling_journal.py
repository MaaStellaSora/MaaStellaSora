"""Whole-record appends and explicit quarantine of undecodable journal lines."""
import hashlib
import json
import os
import time
import uuid
from pathlib import Path


DAMAGE_SUFFIX = ".journal-damage.json"
BAD_BYTES_SUFFIX = ".damaged-records"


def run_journal_path(directory, run_id):
    return directory / "runs" / f"{run_id}.jsonl"


def session_journal_path(directory, session_id):
    return directory / "sessions" / f"{session_id}.jsonl"


def open_run_marker(directory, run_id):
    return directory / "queue" / f"{run_id}.open.json"


def preserve_open_run_marker(directory, manifest, logger) -> bool:
    try:
        write_json(open_run_marker(directory, manifest["run_id"]), manifest)
    except OSError as error:
        logger.error("$agent.custom.action.climb_tower_neural.sampling_marker_open_failed", {"error": str(error)})
        return False
    return True


class JournalRollbackError(OSError):
    def __init__(self, offset, error):
        super().__init__(f"Journal rollback to {offset} failed: {error}")
        self.offset = offset


def rollback(path, offset):
    with Path(path).open("r+b", buffering=0) as stream:
        stream.truncate(offset)


def append_record(path, data):
    """Retry the same bytes once, after undoing a write/flush/close failure."""
    for attempt in range(2):
        offset = None
        try:
            with Path(path).open("a+b", buffering=0) as stream:
                offset = stream.tell()
                if stream.write(data) != len(data):
                    raise OSError("Journal record was only partly written")
                stream.flush()
            return
        except OSError:
            if offset is not None:
                try:
                    rollback(path, offset)
                except OSError as error:
                    raise JournalRollbackError(offset, error) from error
            if attempt:
                raise


def append_json_record(path, row):
    append_record(path, (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))


def _replace_bytes(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.write_bytes(data) != len(data):
        raise OSError("Journal repair was only partly written")
    temporary.replace(path)


def _damage_bytes(line, offset):
    return dict(byte_offset=offset, byte_count=len(line), sha256=hashlib.sha256(line).hexdigest())


def _journal_lines(path):
    lines = Path(path).read_bytes().splitlines(keepends=True)
    offset = 0
    for index, line in enumerate(lines):
        yield line, offset, index == len(lines) - 1
        offset += len(line)


def read_session_journal(path):
    """Read shared records and describe an unfinished final line without editing it."""
    rows = []
    for line, offset, last in _journal_lines(path):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line.decode("utf-8-sig" if offset == 0 else "utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not last or line.endswith((b"\n", b"\r")):
                raise
            return rows, _damage_bytes(line, offset)
    return rows, None


def repair_journal(path):
    """Keep complete independent JSON objects; never guess within a bad line.

    Bad bytes stay local until the committed journal is recycled. Only byte
    counts, hashes and the affected sequence boundary enter structured data.
    """
    path = Path(path)
    metadata_path = path.with_suffix(DAMAGE_SUFFIX)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
    valid, damaged, previous = [], [], {}
    changed = False
    for line, offset, _ in _journal_lines(path):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            damaged.append((line, dict(_damage_bytes(line, offset),
                affected_from_sequence=(previous.get("sequence") or 0) + 1,
                affected_from_run_sequence=(previous.get("run_sequence") or 0) + 1)))
            changed = True
        else:
            if not isinstance(row, dict):
                raise ValueError("Journal records must be JSON objects")
            for _, fragment in damaged:
                if "affected_through_missing_run_sequence" not in fragment:
                    fragment["affected_through_missing_run_sequence"] = (row.get("run_sequence") or 1) - 1
            valid.append(line if line.endswith(b"\n") else line + b"\n")
            changed |= not line.endswith(b"\n")
            previous = row
    if damaged:
        raw_path = path.with_suffix(BAD_BYTES_SUFFIX)
        old_bytes = raw_path.read_bytes() if metadata and raw_path.exists() else b""
        metadata = metadata or dict(fragments=[])
        for raw, fragment in damaged:
            fragment["quarantine_offset"] = len(old_bytes)
            old_bytes += raw
            metadata["fragments"].append(fragment)
        _replace_bytes(raw_path, old_bytes)
        _replace_bytes(metadata_path, (json.dumps(metadata, ensure_ascii=False) + "\n").encode("utf-8"))
    if changed:
        _replace_bytes(path, b"".join(valid))
    return metadata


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
