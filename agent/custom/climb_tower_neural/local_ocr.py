"""In-process local CPU OCR accelerator for climb_tower_neural.

Routes eligible ``run_recognition`` OCR calls through a per-callback Context
wrapper directly to a local ``MaaFramework`` CPU worker, avoiding cross-process
IPC without monkey-patching ``maa.context.Context``:
- ``only_rec=True`` or small ``det+rec`` ROIs (``area < area_threshold``) -> local CPU
- large ``det+rec`` ROIs, unsupported OCR options, or errors -> transparent Host fallback

Assumes the Agent runs in its own OS process separate from the Host, because
``MaaGlobalSetOption`` mutates process-wide ``MaaFramework`` settings.
"""
from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np

from .language import configured_language

if TYPE_CHECKING:
    from maa.define import (
        MaaImageBufferHandle,
        MaaImageListBufferHandle,
        MaaRectHandle,
        MaaResourceHandle,
        MaaStringBufferHandle,
        MaaTaskerHandle,
        RecognitionDetail,
        Rect,
    )

_CV_8UC3 = 16
_WORKER_CLOSE_TIMEOUT_MSG = "previous local OCR worker did not close in time"

_SYNTHETIC_OCR_SUFFIXES = (
    "__文字定位",
    "__数字重读",
    "__结算数字",
    "__结算数字重读",
)

_ALLOWED_OCR_PARAM_KEYS = frozenset({
    "expected",
    "roi",
    "roi_offset",
    "threshold",
    "replace",
    "order_by",
    "index",
    "only_rec",
    "engine",
    "model",
    "color_filter",
    "condition",
})

_V1_FLAT_RECO_KEYS = frozenset({
    "roi",
    "roi_offset",
    "expected",
    "threshold",
    "replace",
    "order_by",
    "index",
    "only_rec",
    "engine",
    "model",
    "color_filter",
    "condition",
    "template",
    "method",
    "green_mask",
    "lower",
    "upper",
    "count",
    "connected",
    "detector",
    "ratio",
    "labels",
    "custom_recognition",
    "custom_recognition_param",
    "all_of",
    "any_of",
})


@dataclass
class _StatBucket:
    count: int = 0
    total_ms: float = 0.0


def _env_override() -> Optional[bool]:
    raw = os.getenv("MAA_LOCAL_OCR")
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return None


def _is_rect4(val: Any) -> bool:
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return False
    return all(isinstance(v, int) and not isinstance(v, bool) for v in val)


def _has_v1_flat_keys(mapping: dict[str, Any]) -> bool:
    return any(k in _V1_FLAT_RECO_KEYS for k in mapping)


def _is_stopping(context: Any) -> bool:
    tasker = getattr(context, "tasker", None)
    return bool(getattr(tasker, "stopping", False))


def _normalize_bgr_image(value: Any) -> Optional[np.ndarray]:
    if not isinstance(value, np.ndarray) or value.dtype != np.uint8:
        return None
    if value.ndim == 2:
        value = value[:, :, np.newaxis]
    elif value.ndim != 3:
        return None
    h, w, c = value.shape
    if h <= 0 or w <= 0:
        return None
    if c == 1:
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[:] = value
        value = out
    elif c == 4:
        value = value[:, :, :3]
    elif c != 3:
        return None
    if not value.flags["C_CONTIGUOUS"]:
        value = np.ascontiguousarray(value)
    return value


def _effective_roi_area(
    roi: list[int] | tuple[int, int, int, int],
    roi_offset: Optional[list[int] | tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
) -> int:
    x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    if x < 0:
        x = img_w + x
    if y < 0:
        y = img_h + y
    if w == 0:
        w = img_w - x
    elif w < 0:
        x = x + w
        w = -w
    if h == 0:
        h = img_h - y
    elif h < 0:
        y = y + h
        h = -h
    if roi_offset is not None:
        ox, oy, ow, oh = (
            int(roi_offset[0]),
            int(roi_offset[1]),
            int(roi_offset[2]),
            int(roi_offset[3]),
        )
        x += ox
        y += oy
        w += ow
        h += oh
    x1 = max(0, min(img_w, x))
    y1 = max(0, min(img_h, y))
    x2 = max(0, min(img_w, x + w))
    y2 = max(0, min(img_h, y + h))
    return max(0, x2 - x1) * max(0, y2 - y1)


def _framework_lib_name() -> str:
    if sys.platform == "win32":
        return "MaaFramework.dll"
    if sys.platform == "darwin":
        return "libMaaFramework.dylib"
    return "libMaaFramework.so"


def _resolve_framework_lib_path() -> Path:
    from maa.library import Library

    lib_name = _framework_lib_name()
    candidates: list[Path] = []
    if Library.framework_libpath:
        candidates.append(Path(Library.framework_libpath))
    if Library.agent_server_libpath:
        candidates.append(Path(Library.agent_server_libpath).parent / lib_name)
    env_bin = os.getenv("MAAFW_BINARY_PATH")
    if env_bin:
        candidates.append(Path(env_bin) / lib_name)
    import maa

    candidates.append(Path(maa.__file__).resolve().parent / "bin" / lib_name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{lib_name} not found")


class _NativeMaaFramework:
    """Process-local MaaFramework ctypes binding with a private log directory.

    Intended for the standalone AgentServer process; ``MaaGlobalSetOption``
    applies to the loaded MaaFramework shared library instance in this process.
    """

    def __init__(self, lib_path: Path):
        self.lib_path = lib_path
        self._log_dir: Optional[str] = None
        if sys.platform == "win32":
            lib: ctypes.CDLL = ctypes.WinDLL(str(lib_path))
        else:
            lib = ctypes.CDLL(str(lib_path))
        self.lib = lib
        self._bind_api(lib)
        self._configure_local_globals()

    @staticmethod
    def _bind_api(lib: ctypes.CDLL) -> None:
        from maa.define import (
            MaaActId,
            MaaBool,
            MaaGlobalOption,
            MaaId,
            MaaImageBufferHandle,
            MaaImageListBufferHandle,
            MaaNodeId,
            MaaOptionValue,
            MaaOptionValueSize,
            MaaRecoId,
            MaaRectHandle,
            MaaResId,
            MaaResOption,
            MaaResourceHandle,
            MaaSize,
            MaaStatus,
            MaaStringBufferHandle,
            MaaTaskId,
            MaaTaskerHandle,
        )

        lib.MaaGlobalSetOption.restype = MaaBool
        lib.MaaGlobalSetOption.argtypes = [MaaGlobalOption, MaaOptionValue, MaaOptionValueSize]

        lib.MaaResourceCreate.restype = MaaResourceHandle
        lib.MaaResourceCreate.argtypes = []
        lib.MaaResourceDestroy.restype = None
        lib.MaaResourceDestroy.argtypes = [MaaResourceHandle]
        lib.MaaResourceSetOption.restype = MaaBool
        lib.MaaResourceSetOption.argtypes = [
            MaaResourceHandle,
            MaaResOption,
            MaaOptionValue,
            MaaOptionValueSize,
        ]
        lib.MaaResourcePostOcrModel.restype = MaaResId
        lib.MaaResourcePostOcrModel.argtypes = [MaaResourceHandle, ctypes.c_char_p]
        lib.MaaResourceWait.restype = MaaStatus
        lib.MaaResourceWait.argtypes = [MaaResourceHandle, MaaResId]
        lib.MaaResourceLoaded.restype = MaaBool
        lib.MaaResourceLoaded.argtypes = [MaaResourceHandle]

        lib.MaaTaskerCreate.restype = MaaTaskerHandle
        lib.MaaTaskerCreate.argtypes = []
        lib.MaaTaskerDestroy.restype = None
        lib.MaaTaskerDestroy.argtypes = [MaaTaskerHandle]
        lib.MaaTaskerBindResource.restype = MaaBool
        lib.MaaTaskerBindResource.argtypes = [MaaTaskerHandle, MaaResourceHandle]
        lib.MaaTaskerPostRecognition.restype = MaaId
        lib.MaaTaskerPostRecognition.argtypes = [
            MaaTaskerHandle,
            ctypes.c_char_p,
            ctypes.c_char_p,
            MaaImageBufferHandle,
        ]
        lib.MaaTaskerPostStop.restype = MaaTaskId
        lib.MaaTaskerPostStop.argtypes = [MaaTaskerHandle]
        lib.MaaTaskerWait.restype = MaaStatus
        lib.MaaTaskerWait.argtypes = [MaaTaskerHandle, MaaTaskId]
        lib.MaaTaskerGetTaskDetail.restype = MaaBool
        lib.MaaTaskerGetTaskDetail.argtypes = [
            MaaTaskerHandle,
            MaaTaskId,
            MaaStringBufferHandle,
            ctypes.POINTER(MaaNodeId),
            ctypes.POINTER(MaaSize),
            ctypes.POINTER(MaaStatus),
        ]
        lib.MaaTaskerGetNodeDetail.restype = MaaBool
        lib.MaaTaskerGetNodeDetail.argtypes = [
            MaaTaskerHandle,
            MaaNodeId,
            MaaStringBufferHandle,
            ctypes.POINTER(MaaRecoId),
            ctypes.POINTER(MaaActId),
            ctypes.POINTER(MaaBool),
        ]
        lib.MaaTaskerGetRecognitionDetail.restype = MaaBool
        lib.MaaTaskerGetRecognitionDetail.argtypes = [
            MaaTaskerHandle,
            MaaRecoId,
            MaaStringBufferHandle,
            MaaStringBufferHandle,
            ctypes.POINTER(MaaBool),
            MaaRectHandle,
            MaaStringBufferHandle,
            MaaImageBufferHandle,
            MaaImageListBufferHandle,
        ]
        lib.MaaTaskerClearCache.restype = MaaBool
        lib.MaaTaskerClearCache.argtypes = [MaaTaskerHandle]

        lib.MaaImageBufferCreate.restype = MaaImageBufferHandle
        lib.MaaImageBufferCreate.argtypes = []
        lib.MaaImageBufferDestroy.restype = None
        lib.MaaImageBufferDestroy.argtypes = [MaaImageBufferHandle]
        lib.MaaImageBufferSetRawData.restype = MaaBool
        lib.MaaImageBufferSetRawData.argtypes = [
            MaaImageBufferHandle,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]

        lib.MaaStringBufferCreate.restype = MaaStringBufferHandle
        lib.MaaStringBufferCreate.argtypes = []
        lib.MaaStringBufferDestroy.restype = None
        lib.MaaStringBufferDestroy.argtypes = [MaaStringBufferHandle]
        lib.MaaStringBufferGet.restype = ctypes.c_void_p
        lib.MaaStringBufferGet.argtypes = [MaaStringBufferHandle]
        lib.MaaStringBufferSize.restype = MaaSize
        lib.MaaStringBufferSize.argtypes = [MaaStringBufferHandle]

        lib.MaaRectCreate.restype = MaaRectHandle
        lib.MaaRectCreate.argtypes = []
        lib.MaaRectDestroy.restype = None
        lib.MaaRectDestroy.argtypes = [MaaRectHandle]
        lib.MaaRectGetX.restype = ctypes.c_int32
        lib.MaaRectGetX.argtypes = [MaaRectHandle]
        lib.MaaRectGetY.restype = ctypes.c_int32
        lib.MaaRectGetY.argtypes = [MaaRectHandle]
        lib.MaaRectGetW.restype = ctypes.c_int32
        lib.MaaRectGetW.argtypes = [MaaRectHandle]
        lib.MaaRectGetH.restype = ctypes.c_int32
        lib.MaaRectGetH.argtypes = [MaaRectHandle]

        lib.MaaImageListBufferCreate.restype = MaaImageListBufferHandle
        lib.MaaImageListBufferCreate.argtypes = []
        lib.MaaImageListBufferDestroy.restype = None
        lib.MaaImageListBufferDestroy.argtypes = [MaaImageListBufferHandle]

    def _configure_local_globals(self) -> None:
        from maa.define import MaaGlobalOptionEnum, MaaLoggingLevel

        self._log_dir = tempfile.mkdtemp(prefix="maa_local_ocr_")
        try:
            log_dir_bytes = self._log_dir.encode("utf-8")
            if not self.lib.MaaGlobalSetOption(
                MaaGlobalOptionEnum.LogDir,
                ctypes.c_char_p(log_dir_bytes),
                len(log_dir_bytes),
            ):
                raise RuntimeError("Failed to set isolated LogDir for local MaaFramework")

            false_val = ctypes.c_bool(False)
            for opt in (
                MaaGlobalOptionEnum.SaveDraw,
                MaaGlobalOptionEnum.SaveOnError,
                MaaGlobalOptionEnum.DebugMode,
                MaaGlobalOptionEnum.RecoImageRaw,
                MaaGlobalOptionEnum.RecoImageDraws,
            ):
                self.lib.MaaGlobalSetOption(opt, ctypes.byref(false_val), ctypes.sizeof(false_val))

            off_level = MaaLoggingLevel(0)
            self.lib.MaaGlobalSetOption(
                MaaGlobalOptionEnum.StdoutLevel,
                ctypes.byref(off_level),
                ctypes.sizeof(off_level),
            )
        except Exception:
            self.cleanup()
            raise

    def cleanup(self) -> None:
        if self._log_dir:
            shutil.rmtree(self._log_dir, ignore_errors=True)
            self._log_dir = None

    def read_string_buffer(self, handle: MaaStringBufferHandle) -> str:
        ptr = self.lib.MaaStringBufferGet(handle)
        size = int(self.lib.MaaStringBufferSize(handle))
        if not ptr or size <= 0:
            return ""
        return ctypes.string_at(ptr, size).decode("utf-8", errors="replace")

    def read_rect_buffer(self, handle: MaaRectHandle) -> Rect:
        from maa.define import Rect

        return Rect(
            int(self.lib.MaaRectGetX(handle)),
            int(self.lib.MaaRectGetY(handle)),
            int(self.lib.MaaRectGetW(handle)),
            int(self.lib.MaaRectGetH(handle)),
        )


class _LocalOcrWorker:
    """Single CPU MaaFramework Resource + Tasker worker with watchdog timeout."""

    def __init__(
        self,
        fw: _NativeMaaFramework,
        model_dir: Path,
        timeout_s: float,
        *,
        logger: Any = None,
    ):
        from maa.define import (
            MaaInferenceDeviceEnum,
            MaaInferenceExecutionProviderEnum,
            MaaResOptionEnum,
            Status,
        )

        self._fw = fw
        self._logger = logger
        self._timeout_s = max(0.0, float(timeout_s))
        self._lock = threading.Lock()
        self._closed = False
        self._res: Optional[MaaResourceHandle] = None
        self._tasker: Optional[MaaTaskerHandle] = None
        self._img_buf: Optional[MaaImageBufferHandle] = None
        self._raw_buf: Optional[MaaImageBufferHandle] = None
        self._draws_buf: Optional[MaaImageListBufferHandle] = None
        self._str_entry: Optional[MaaStringBufferHandle] = None
        self._str_name: Optional[MaaStringBufferHandle] = None
        self._str_algo: Optional[MaaStringBufferHandle] = None
        self._str_detail: Optional[MaaStringBufferHandle] = None
        self._rect_buf: Optional[MaaRectHandle] = None

        self._wd_cond = threading.Condition()
        self._wd_stop = False
        self._wd_armed = False
        self._wd_posting = False
        self._wd_gen = 0
        self._wd_deadline: Optional[float] = None
        self._wd_stop_check: Optional[Callable[[], bool]] = None
        self._wd_thread: Optional[threading.Thread] = None

        lib = fw.lib
        try:
            self._res = lib.MaaResourceCreate()
            if not self._res:
                raise RuntimeError("MaaResourceCreate failed")

            cep = ctypes.c_int32(int(MaaInferenceExecutionProviderEnum.CPU))
            cdev = ctypes.c_int32(int(MaaInferenceDeviceEnum.CPU))
            if not lib.MaaResourceSetOption(
                self._res,
                MaaResOptionEnum.InferenceExecutionProvider,
                ctypes.byref(cep),
                ctypes.sizeof(cep),
            ):
                raise RuntimeError("Set CPU EP failed")
            if not lib.MaaResourceSetOption(
                self._res,
                MaaResOptionEnum.InferenceDevice,
                ctypes.byref(cdev),
                ctypes.sizeof(cdev),
            ):
                raise RuntimeError("Set CPU Device failed")

            res_id = lib.MaaResourcePostOcrModel(self._res, str(model_dir).encode("utf-8"))
            status = Status(lib.MaaResourceWait(self._res, res_id))
            if not status.succeeded or not lib.MaaResourceLoaded(self._res):
                raise RuntimeError(f"Load OCR model failed: {model_dir}")

            self._tasker = lib.MaaTaskerCreate()
            if not self._tasker:
                raise RuntimeError("MaaTaskerCreate failed")
            if not lib.MaaTaskerBindResource(self._tasker, self._res):
                raise RuntimeError("MaaTaskerBindResource failed")

            self._img_buf = lib.MaaImageBufferCreate()
            self._raw_buf = lib.MaaImageBufferCreate()
            self._draws_buf = lib.MaaImageListBufferCreate()
            self._str_entry = lib.MaaStringBufferCreate()
            self._str_name = lib.MaaStringBufferCreate()
            self._str_algo = lib.MaaStringBufferCreate()
            self._str_detail = lib.MaaStringBufferCreate()
            self._rect_buf = lib.MaaRectCreate()
            if not all((
                self._img_buf,
                self._raw_buf,
                self._draws_buf,
                self._str_entry,
                self._str_name,
                self._str_algo,
                self._str_detail,
                self._rect_buf,
            )):
                raise RuntimeError("Native buffer allocation failed")

            self._wd_thread = threading.Thread(
                target=self._watchdog_loop,
                name="local-ocr-watchdog",
                daemon=True,
            )
            self._wd_thread.start()
        except Exception:
            self.close()
            raise

    @property
    def watchdog_alive(self) -> bool:
        with self._wd_cond:
            return self._wd_thread is not None and self._wd_thread.is_alive()

    @property
    def is_stopped(self) -> bool:
        with self._wd_cond:
            return self._closed or self._wd_stop

    def _log_debug(self, message: str, *args: Any) -> None:
        if self._logger is not None:
            self._logger.debug(message, *args)

    def _watchdog_loop(self) -> None:
        while True:
            stop_check: Optional[Callable[[], bool]] = None
            deadline: Optional[float] = None
            gen = 0
            with self._wd_cond:
                if self._wd_stop:
                    return
                if not self._wd_armed:
                    self._wd_cond.wait()
                    continue
                gen = self._wd_gen
                deadline = self._wd_deadline
                stop_check = self._wd_stop_check

            stopped = False
            if stop_check is not None:
                try:
                    stopped = bool(stop_check())
                except Exception as exc:
                    self._log_debug("[LocalOCR] watchdog stop_check 异常: %s", exc)
                    stopped = False

            should_post_stop = False
            tasker = None
            with self._wd_cond:
                if self._wd_stop:
                    return
                if not self._wd_armed or self._wd_gen != gen:
                    continue
                expired = deadline is not None and (deadline - time.monotonic()) <= 0
                if stopped or expired:
                    should_post_stop = True
                    self._wd_armed = False
                    self._wd_posting = True
                    self._wd_deadline = None
                    self._wd_stop_check = None
                    tasker = self._tasker
                else:
                    if deadline is None:
                        wait_s = 0.1
                    else:
                        remaining = deadline - time.monotonic()
                        wait_s = min(0.1, remaining) if stop_check is not None else remaining
                    self._wd_cond.wait(timeout=max(0.0, wait_s))
                    continue

            if should_post_stop:
                try:
                    if tasker:
                        stop_id = self._fw.lib.MaaTaskerPostStop(tasker)
                        if not stop_id:
                            self._log_debug(
                                "[LocalOCR] watchdog MaaTaskerPostStop 返回无效 ID: %s", stop_id
                            )
                except Exception as exc:
                    self._log_debug("[LocalOCR] watchdog MaaTaskerPostStop 异常: %s", exc)
                finally:
                    with self._wd_cond:
                        self._wd_posting = False
                        self._wd_cond.notify_all()

    def _arm_watchdog(self, stop_check: Optional[Callable[[], bool]]) -> None:
        if self._timeout_s <= 0 and stop_check is None:
            return
        with self._wd_cond:
            if self._wd_thread is None or not self._wd_thread.is_alive():
                return
            self._wd_gen += 1
            self._wd_armed = True
            self._wd_stop_check = stop_check
            self._wd_deadline = (time.monotonic() + self._timeout_s) if self._timeout_s > 0 else None
            self._wd_cond.notify()

    def _disarm_watchdog(self) -> None:
        with self._wd_cond:
            self._wd_armed = False
            self._wd_deadline = None
            self._wd_stop_check = None
            while self._wd_posting:
                self._wd_cond.wait()

    def close(self, timeout: Optional[float] = None) -> bool:
        """Stop the watchdog and destroy native handles.

        Returns True when all native handles were safely destroyed (or already
        closed), and False if an in-flight call or watchdog did not exit within
        ``timeout`` (leaving native handles and watchdog untouched to avoid UAF).
        """
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        if deadline is None:
            acquired = self._lock.acquire()
        else:
            acquired = self._lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
        if not acquired:
            return False
        try:
            if self._closed:
                return True
            with self._wd_cond:
                self._wd_stop = True
                self._wd_armed = False
                self._wd_deadline = None
                self._wd_stop_check = None
                wd_thread = self._wd_thread
                self._wd_cond.notify_all()
            if wd_thread is not None and wd_thread.is_alive():
                join_timeout = 1.0 if deadline is None else max(0.0, deadline - time.monotonic())
                wd_thread.join(timeout=join_timeout)
                if wd_thread.is_alive():
                    return False
            with self._wd_cond:
                self._wd_thread = None
            self._closed = True
            lib = self._fw.lib
            if self._tasker:
                lib.MaaTaskerDestroy(self._tasker)
                self._tasker = None
            if self._res:
                lib.MaaResourceDestroy(self._res)
                self._res = None
            if self._img_buf:
                lib.MaaImageBufferDestroy(self._img_buf)
                self._img_buf = None
            if self._raw_buf:
                lib.MaaImageBufferDestroy(self._raw_buf)
                self._raw_buf = None
            if self._draws_buf:
                lib.MaaImageListBufferDestroy(self._draws_buf)
                self._draws_buf = None
            for attr in ("_str_entry", "_str_name", "_str_algo", "_str_detail"):
                handle = getattr(self, attr)
                if handle:
                    lib.MaaStringBufferDestroy(handle)
                    setattr(self, attr, None)
            if self._rect_buf:
                lib.MaaRectDestroy(self._rect_buf)
                self._rect_buf = None
            return True
        finally:
            self._lock.release()

    def recognize(
        self,
        entry: str,
        param: dict[str, Any],
        image: np.ndarray,
        *,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[RecognitionDetail]:
        from maa.define import (
            AlgorithmEnum,
            MaaActId,
            MaaBool,
            MaaNodeId,
            MaaRecoId,
            MaaSize,
            MaaStatus,
            MaaTaskId,
            OCRResult,
            RecognitionDetail,
            Status,
        )

        param_bytes = json.dumps(param, ensure_ascii=False).encode("utf-8")
        lib = self._fw.lib
        with self._lock:
            if self._closed or self._wd_stop or not self._tasker:
                return None
            if not lib.MaaImageBufferSetRawData(
                self._img_buf,
                image.ctypes.data,
                int(image.shape[1]),
                int(image.shape[0]),
                _CV_8UC3,
            ):
                return None

            task_id = int(
                lib.MaaTaskerPostRecognition(
                    self._tasker,
                    b"OCR",
                    param_bytes,
                    self._img_buf,
                )
            )
            if not task_id:
                return None

            try:
                self._arm_watchdog(stop_check)
                try:
                    wait_status = Status(lib.MaaTaskerWait(self._tasker, MaaTaskId(task_id)))
                finally:
                    self._disarm_watchdog()
                if not wait_status.succeeded:
                    return None

                size = MaaSize()
                c_status = MaaStatus()
                if not lib.MaaTaskerGetTaskDetail(
                    self._tasker,
                    MaaTaskId(task_id),
                    self._str_entry,
                    None,
                    ctypes.byref(size),
                    ctypes.byref(c_status),
                ):
                    return None
                n_nodes = int(size.value)
                if n_nodes != 1:
                    return None

                node_ids = (MaaNodeId * n_nodes)()
                if not lib.MaaTaskerGetTaskDetail(
                    self._tasker,
                    MaaTaskId(task_id),
                    self._str_entry,
                    node_ids,
                    ctypes.byref(size),
                    ctypes.byref(c_status),
                ):
                    return None

                node_id = int(node_ids[0])
                c_reco_id = MaaRecoId()
                c_act_id = MaaActId()
                c_completed = MaaBool()
                if not lib.MaaTaskerGetNodeDetail(
                    self._tasker,
                    MaaNodeId(node_id),
                    self._str_name,
                    ctypes.byref(c_reco_id),
                    ctypes.byref(c_act_id),
                    ctypes.byref(c_completed),
                ):
                    return None
                reco_id = int(c_reco_id.value)
                if not reco_id:
                    return None

                c_hit = MaaBool()
                if not lib.MaaTaskerGetRecognitionDetail(
                    self._tasker,
                    MaaRecoId(reco_id),
                    self._str_name,
                    self._str_algo,
                    ctypes.byref(c_hit),
                    self._rect_buf,
                    self._str_detail,
                    self._raw_buf,
                    self._draws_buf,
                ):
                    return None

                detail_str = self._fw.read_string_buffer(self._str_detail)
                algo_str = self._fw.read_string_buffer(self._str_algo) or "OCR"
                hit = bool(c_hit.value)
                box = self._fw.read_rect_buffer(self._rect_buf) if hit else None
            finally:
                lib.MaaTaskerClearCache(self._tasker)

        if algo_str != "OCR":
            return None

        def _to_ocr_result(row: dict[str, Any]) -> Any:
            return OCRResult(box=row["box"], text=row["text"], score=row["score"])

        raw_detail = json.loads(detail_str) if detail_str else {}
        all_results = [_to_ocr_result(row) for row in raw_detail.get("all", [])]
        filtered_results = [_to_ocr_result(row) for row in raw_detail.get("filtered", [])]
        raw_best = raw_detail.get("best")
        best_result = _to_ocr_result(raw_best) if raw_best else None

        return RecognitionDetail(
            reco_id=reco_id,
            name=entry,
            algorithm=AlgorithmEnum.OCR,
            hit=hit,
            box=box,
            all_results=all_results,
            filtered_results=filtered_results,
            best_result=best_result,
            raw_detail=raw_detail,
            raw_image=np.empty((0, 0, 3), dtype=np.uint8),
            draw_images=[],
        )


class _LocalOcrContext:
    """A Context view passed only to neural callbacks; Maa Context is untouched."""

    __slots__ = ("_context", "_router")

    def __init__(self, context: Any, router: LocalOcrRouter):
        self._context = context
        self._router = router

    def __getattr__(self, name: str) -> Any:
        return getattr(self._context, name)

    def for_callback(self, context: Any) -> _LocalOcrContext:
        if hasattr(type(self._context), "for_callback"):
            context = self._context.for_callback(context)
        return self._router.wrap_context(context)

    def override_pipeline(self, *args: Any, **kwargs: Any) -> Any:
        result = self._context.override_pipeline(*args, **kwargs)
        self._router.invalidate_node_cache()
        return result

    def run_recognition(
        self,
        entry: str,
        image: Any,
        pipeline_override: Optional[dict[str, Any]] = None,
    ) -> Any:
        return self._router.run_recognition(self._context, entry, image, pipeline_override)


def _atexit_close_ref(ref: weakref.ReferenceType[LocalOcrRouter]) -> None:
    router = ref()
    if router is not None:
        router.close(timeout=0.5)


class LocalOcrRouter:
    """Per-runtime pure local CPU OCR router with transparent Host fallback."""

    DEFAULT_AREA_THRESHOLD = 20_000
    DEFAULT_CALL_TIMEOUT_S = 5.0
    MAX_CONSECUTIVE_FAILURES = 3

    def __init__(
        self,
        app_dir: Path,
        logger: Any = None,
        *,
        area_threshold: Optional[int] = None,
        call_timeout_s: Optional[float] = None,
        enabled: Optional[bool] = None,
        worker_factory: Optional[Callable[[Path], Any]] = None,
        fw_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._app_dir = Path(app_dir).resolve()
        self._logger = logger
        self._explicit_enabled: Optional[bool] = None if enabled is None else bool(enabled)
        self._task_enabled = False
        self._area_threshold = (
            self.DEFAULT_AREA_THRESHOLD
            if area_threshold is None
            else max(0, int(area_threshold))
        )
        self._call_timeout_s = (
            self.DEFAULT_CALL_TIMEOUT_S
            if call_timeout_s is None
            else max(0.0, float(call_timeout_s))
        )
        self._worker_factory = worker_factory
        self._fw_factory = fw_factory

        self._active = False
        self._disabled_reason: Optional[str] = None
        self._logged_ready = False
        self._logged_once = False

        self._init_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._stats_lock = threading.Lock()

        self._fw: Optional[_NativeMaaFramework] = None
        self._worker: Optional[Any] = None
        self._model_dir: Optional[Path] = None
        self._node_cache: dict[str, Optional[dict[str, Any]]] = {}
        self._lang_model_dir: Optional[Path] = None
        self._cache_gen = 0

        self._task_gen = 0
        self._consecutive_failures = 0
        self._tripped = False
        self._stats: dict[str, _StatBucket] = {}

        self._atexit_cb: Optional[Callable[[], None]] = (
            lambda ref=weakref.ref(self): _atexit_close_ref(ref)
        )
        atexit.register(self._atexit_cb)

    @property
    def enabled(self) -> bool:
        if self._disabled_reason is not None:
            return False
        if self._explicit_enabled is not None:
            return self._explicit_enabled
        env = _env_override()
        if env is not None:
            return env
        return self._task_enabled

    @property
    def is_tripped(self) -> bool:
        with self._stats_lock:
            return self._tripped

    def stats_snapshot(self) -> dict[str, tuple[int, float]]:
        with self._stats_lock:
            return {k: (b.count, b.total_ms) for k, b in self._stats.items()}

    def invalidate_node_cache(self) -> None:
        with self._cache_lock:
            self._cache_gen += 1
            self._node_cache.clear()

    def wrap_context(self, context: Any) -> Any:
        if context is None:
            return None
        if isinstance(context, _LocalOcrContext) and context._router is self:
            return context
        return _LocalOcrContext(context, self)

    def activate(self, *, enabled: Optional[bool] = None) -> None:
        with self._init_lock:
            self._disabled_reason = None
            self._logged_once = False
            if enabled is not None:
                self._task_enabled = bool(enabled)
            self._active = True
        with self._cache_lock:
            self._cache_gen += 1
            self._node_cache.clear()
            self._lang_model_dir = None
        with self._stats_lock:
            self._task_gen += 1
            self._stats.clear()
            self._consecutive_failures = 0
            self._tripped = False
        self._log_debug(
            "[LocalOCR] 任务启动：enabled=%s (task_option=%s, env_override=%s)",
            self.enabled,
            self._task_enabled,
            _env_override(),
        )

    def deactivate(self) -> None:
        self._log_summary()
        with self._init_lock:
            self._active = False
            self._task_enabled = False
        with self._cache_lock:
            self._cache_gen += 1
            self._node_cache.clear()
            self._lang_model_dir = None
        with self._stats_lock:
            self._task_gen += 1

    def close(self, timeout: Optional[float] = None) -> bool:
        with self._init_lock:
            self._active = False
            self._task_enabled = False
            if self._worker is not None:
                if not self._worker.close(timeout=timeout):
                    return False
                self._worker = None
            self._model_dir = None
            if self._fw is not None:
                self._fw.cleanup()
                self._fw = None
            if self._atexit_cb is not None:
                atexit.unregister(self._atexit_cb)
                self._atexit_cb = None
            return True

    def run_recognition(
        self,
        context: Any,
        entry: str,
        image: Any,
        pipeline_override: Optional[dict[str, Any]] = None,
    ) -> Any:
        with self._stats_lock:
            task_gen = self._task_gen
        fallback_bucket = "host_fallback"
        if (
            self._active
            and self.enabled
            and self._disabled_reason is None
            and not self.is_tripped
            and not _is_stopping(context)
        ):
            detail, fallback_bucket = self._try_local_ocr(
                context, entry, image, pipeline_override, task_gen
            )
            if detail is not None:
                return detail

        t0 = time.perf_counter()
        if pipeline_override is None:
            result = context.run_recognition(entry, image)
        else:
            result = context.run_recognition(entry, image, pipeline_override)
        if self._active:
            self._record_call(fallback_bucket, (time.perf_counter() - t0) * 1000.0, task_gen=task_gen)
        return result

    def _record_call(self, key: str, elapsed_ms: float = 0.0, *, task_gen: Optional[int] = None) -> None:
        with self._stats_lock:
            if task_gen is not None and task_gen != self._task_gen:
                return
            bucket = self._stats.get(key)
            if bucket is None:
                self._stats[key] = _StatBucket(1, elapsed_ms)
            else:
                bucket.count += 1
                bucket.total_ms += elapsed_ms

    def _record_local_failure(self, reason: str, *, task_gen: Optional[int] = None) -> None:
        tripped_now = False
        with self._stats_lock:
            if task_gen is not None and task_gen != self._task_gen:
                return
            self._consecutive_failures += 1
            count = self._consecutive_failures
            bucket = self._stats.get("local_errors")
            if bucket is None:
                self._stats["local_errors"] = _StatBucket(1, 0.0)
            else:
                bucket.count += 1
            if count >= self.MAX_CONSECUTIVE_FAILURES and not self._tripped:
                self._tripped = True
                tripped_now = True
        if tripped_now:
            self._log_warning(
                "$agent.custom.action.climb_tower_neural.hybrid_accel_tripped",
                {"count": self.MAX_CONSECUTIVE_FAILURES, "reason": reason},
            )
            self._log_debug(
                "[LocalOCR] 连续 %d 次本地识别失败，本次任务熔断并全部回退至 Host（最近错误: %s）",
                self.MAX_CONSECUTIVE_FAILURES,
                reason,
            )
        else:
            self._log_debug("[LocalOCR] 本地 CPU OCR 失败，回退 Host: %s", reason)

    def _log_summary(self) -> None:
        with self._stats_lock:
            snapshot = {k: (b.count, b.total_ms) for k, b in self._stats.items()}
            tripped = self._tripped
            self._stats.clear()
        if not snapshot:
            return
        parts = []
        for key in ("local_cpu", "host_large_roi", "host_fallback", "local_errors"):
            if key in snapshot:
                cnt, ms = snapshot[key]
                if ms > 0:
                    parts.append(f"{key}={cnt}({ms:.0f}ms, avg={ms / cnt:.1f}ms)")
                else:
                    parts.append(f"{key}={cnt}")
        if tripped:
            parts.append("circuit_breaker=tripped")
        self._log_debug("[LocalOCR] 本次任务统计: %s", ", ".join(parts))

    def _log_debug(self, message: str, *args: Any) -> None:
        if self._logger is not None:
            self._logger.debug(message, *args)

    def _log_warning(self, message: str, variables: Optional[dict[str, Any]] = None) -> None:
        warn = getattr(self._logger, "warning", None)
        if callable(warn):
            if variables is None:
                warn(message)
            else:
                warn(message, variables)

    def _disable_with_warning(self, reason_prefix: str, exc: Exception, debug_msg: str) -> None:
        self._disabled_reason = f"{reason_prefix}: {exc}"
        if not self._logged_once:
            self._logged_once = True
            self._log_warning(
                "$agent.custom.action.climb_tower_neural.hybrid_accel_init_failed",
                {"error": str(exc)},
            )
            self._log_debug(debug_msg)

    def _get_base_node(self, context: Any, entry: str) -> Optional[dict[str, Any]]:
        with self._cache_lock:
            if entry in self._node_cache:
                return self._node_cache[entry]
            cache_gen = self._cache_gen
        data = context.get_node_data(entry)
        cached = data if isinstance(data, dict) else None
        with self._cache_lock:
            if self._cache_gen == cache_gen:
                self._node_cache[entry] = cached
        return cached

    def _resolve_model_dir(self, context: Any) -> Optional[Path]:
        with self._cache_lock:
            if self._lang_model_dir is not None:
                return self._lang_model_dir
            cache_gen = self._cache_gen
        lang = "cn"
        try:
            lang = configured_language(context)
        except Exception as exc:
            self._log_debug("[LocalOCR] 读取语言配置失败，回退 base 模型: %s", exc)

        base_dir = self._app_dir / "resource" / "base" / "model" / "ocr"
        lang_dir = self._app_dir / "resource" / lang / "model" / "ocr"
        chosen = lang_dir if lang and lang != "base" and lang_dir.is_dir() else base_dir
        if not chosen.is_dir():
            return None
        with self._cache_lock:
            if self._cache_gen == cache_gen:
                self._lang_model_dir = chosen
        return chosen

    @staticmethod
    def _is_self_contained_synthetic_ocr(entry: str, override_node: Optional[dict[str, Any]]) -> bool:
        """Synthetic nodes (e.g. X__文字定位) do not exist in pipeline JSON; skip get_node_data."""
        if entry.startswith("__") or not entry.endswith(_SYNTHETIC_OCR_SUFFIXES) or override_node is None:
            return False
        if _has_v1_flat_keys(override_node):
            return False
        reco = override_node.get("recognition")
        if not isinstance(reco, dict) or reco.get("type") != "OCR":
            return False
        param = reco.get("param")
        return isinstance(param, dict) and _is_rect4(param.get("roi"))

    def _resolve_ocr_param(
        self,
        context: Any,
        entry: str,
        pipeline_override: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        if not isinstance(entry, str) or not entry:
            return None

        override_node: Optional[dict[str, Any]] = None
        if pipeline_override is not None:
            if not isinstance(pipeline_override, dict):
                return None
            if entry not in pipeline_override and _has_v1_flat_keys(pipeline_override):
                return None
            raw_ov = pipeline_override.get(entry)
            if raw_ov is not None:
                if not isinstance(raw_ov, dict):
                    return None
                override_node = raw_ov

        if self._is_self_contained_synthetic_ocr(entry, override_node):
            base_node: Optional[dict[str, Any]] = None
        else:
            base_node = self._get_base_node(context, entry)

        if base_node is None and override_node is None:
            return None

        enabled = True
        inverse = False
        if isinstance(base_node, dict):
            if "enabled" in base_node:
                enabled = bool(base_node["enabled"])
            if "inverse" in base_node:
                inverse = bool(base_node["inverse"])
        if override_node is not None:
            if _has_v1_flat_keys(override_node):
                return None
            if "enabled" in override_node:
                enabled = bool(override_node["enabled"])
            if "inverse" in override_node:
                inverse = bool(override_node["inverse"])
        if not enabled or inverse:
            return None

        reco_type: Optional[str] = None
        param: dict[str, Any] = {}

        if isinstance(base_node, dict):
            base_reco = base_node.get("recognition")
            if isinstance(base_reco, dict):
                reco_type = base_reco.get("type")
                base_param = base_reco.get("param")
                if isinstance(base_param, dict):
                    param.update(base_param)
            elif isinstance(base_reco, str):
                return None

        if override_node is not None and "recognition" in override_node:
            ov_reco = override_node["recognition"]
            if not isinstance(ov_reco, dict):
                return None
            ov_type = ov_reco.get("type")
            if ov_type is not None:
                if ov_type != reco_type:
                    param = {}
                reco_type = ov_type
            ov_param = ov_reco.get("param")
            if ov_param is not None:
                if not isinstance(ov_param, dict):
                    return None
                param.update(ov_param)

        if reco_type != "OCR":
            return None
        if not set(param).issubset(_ALLOWED_OCR_PARAM_KEYS):
            return None
        if not _is_rect4(param.get("roi")):
            return None
        roi_offset = param.get("roi_offset")
        if roi_offset is not None and not _is_rect4(roi_offset):
            return None
        if param.get("color_filter"):
            return None
        if param.get("engine") not in (None, "", "Default"):
            return None
        if param.get("model") or param.get("condition"):
            return None

        return param

    def _ensure_worker(self, model_dir: Path) -> Optional[Any]:
        with self._init_lock:
            if not self._active or self._disabled_reason is not None or self._tripped:
                return None

            if self._worker is not None and getattr(self._worker, "is_stopped", False):
                if not self._worker.close(timeout=0.1):
                    self._disable_with_warning(
                        "worker_close_timeout",
                        TimeoutError(_WORKER_CLOSE_TIMEOUT_MSG),
                        "[LocalOCR] 旧 Worker 已停止且未能在超时内释放，本次任务回退至 Host",
                    )
                    return None
                self._worker = None
                self._model_dir = None
                self._logged_ready = False

            if self._model_dir is not None and self._model_dir != model_dir:
                if self._worker is not None:
                    if not self._worker.close(timeout=0.5):
                        self._disable_with_warning(
                            "worker_close_timeout",
                            TimeoutError(_WORKER_CLOSE_TIMEOUT_MSG),
                            "[LocalOCR] 切换模型目录时旧 Worker 未能在超时内关闭，本次任务回退至 Host",
                        )
                        return None
                    self._worker = None
                self._model_dir = None
                self._logged_ready = False

            if self._fw is None and (self._fw_factory is not None or self._worker_factory is None):
                try:
                    self._fw = (
                        self._fw_factory()
                        if self._fw_factory is not None
                        else _NativeMaaFramework(_resolve_framework_lib_path())
                    )
                except Exception as exc:
                    self._disable_with_warning(
                        "lib_load_failed",
                        exc,
                        f"[LocalOCR] 加载本地 MaaFramework 失败，回退至 Host: {exc}",
                    )
                    return None

            if self._worker is None:
                try:
                    self._worker = (
                        self._worker_factory(model_dir)
                        if self._worker_factory is not None
                        else _LocalOcrWorker(
                            self._fw,
                            model_dir,
                            self._call_timeout_s,
                            logger=self._logger,
                        )
                    )
                    self._model_dir = model_dir
                    if self._worker_factory is None and not self._logged_ready:
                        self._logged_ready = True
                        self._log_debug(
                            "[LocalOCR] 本地 CPU OCR 已就绪（大 ROI 阈值=%d px²，超时=%.1fs，模型=%s）",
                            self._area_threshold,
                            self._call_timeout_s,
                            model_dir.parents[1].name,
                        )
                except Exception as exc:
                    self._disable_with_warning(
                        "cpu_init_failed",
                        exc,
                        f"[LocalOCR] 本地 CPU OCR 初始化失败，回退至 Host: {exc}",
                    )
                    return None

            return self._worker

    def _try_local_ocr(
        self,
        context: Any,
        entry: str,
        image: Any,
        pipeline_override: Optional[dict[str, Any]],
        task_gen: int,
    ) -> tuple[Optional[RecognitionDetail], str]:
        try:
            param = self._resolve_ocr_param(context, entry, pipeline_override)
            if param is None:
                return None, "host_fallback"

            bgr = _normalize_bgr_image(image)
            if bgr is None:
                return None, "host_fallback"

            only_rec = bool(param.get("only_rec", False))
            if not only_rec:
                area = _effective_roi_area(
                    param["roi"],
                    param.get("roi_offset"),
                    int(bgr.shape[1]),
                    int(bgr.shape[0]),
                )
                if area >= self._area_threshold:
                    return None, "host_large_roi"

            model_dir = self._resolve_model_dir(context)
            if model_dir is None:
                missing_dir = self._app_dir / "resource" / "base" / "model" / "ocr"
                with self._init_lock:
                    self._disable_with_warning(
                        "model_dir_missing",
                        FileNotFoundError(str(missing_dir)),
                        f"[LocalOCR] 未找到本地 OCR 模型目录，本次任务回退至 Host: {missing_dir}",
                    )
                return None, "host_fallback"

            worker = self._ensure_worker(model_dir)
            if worker is None:
                return None, "host_fallback"
        except Exception as exc:
            self._log_debug("[LocalOCR] 本地 CPU OCR 准备阶段失败，回退 Host: %s", exc)
            return None, "host_fallback"

        try:
            t0 = time.perf_counter()
            detail = worker.recognize(
                entry,
                param,
                bgr,
                stop_check=lambda: _is_stopping(context),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if detail is None:
                if not _is_stopping(context):
                    self._record_local_failure("local_cpu returned None or timed out", task_gen=task_gen)
                return None, "host_fallback"

            with self._stats_lock:
                if task_gen == self._task_gen:
                    self._consecutive_failures = 0
            self._record_call("local_cpu", elapsed_ms, task_gen=task_gen)
            return detail, "local_cpu"
        except Exception as exc:
            if self._logger is not None:
                self._logger.debug("[LocalOCR] 本地 CPU OCR 异常详情", exc_info=True)
            self._record_local_failure(str(exc), task_gen=task_gen)
            return None, "host_fallback"
