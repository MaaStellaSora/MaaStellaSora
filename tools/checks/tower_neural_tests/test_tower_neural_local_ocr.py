"""Unit tests for pure local CPU OCR routing (no global Context patch, no sleeps)."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
NEURAL_DIR = REPO_ROOT / "agent" / "custom" / "climb_tower_neural"


def _load_neural_modules():
    """Load local_ocr and its dependencies without requiring maa."""
    pkg_name = "climb_tower_neural_testpkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(NEURAL_DIR)]
        sys.modules[pkg_name] = pkg
    for mod_name in ("paths", "language", "local_ocr"):
        full = f"{pkg_name}.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, NEURAL_DIR / f"{mod_name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.local_ocr"]


def _load_real_recognition_context_cls():
    """Load real sampling_evidence._RecognitionContext with minimal stubs."""
    pkg_name = "climb_tower_neural_testpkg"
    for stub_name, attrs in (
        (f"{pkg_name}.name_matching", {"identity_key": lambda x: x, "is_anonymous_non_target": lambda x: False}),
        (f"{pkg_name}.research_compaction", {"snapshot": lambda x: x}),
        (f"{pkg_name}.session", {"LINK_FIELDS": ()}),
    ):
        if stub_name not in sys.modules:
            m = types.ModuleType(stub_name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[stub_name] = m
    full = f"{pkg_name}.sampling_evidence"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, NEURAL_DIR / "sampling_evidence.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[full]._RecognitionContext


local_ocr = _load_neural_modules()
RealRecognitionContext = _load_real_recognition_context_cls()


class _FakeTasker:
    def __init__(self, stopping: bool = False):
        self.stopping = stopping


class _FakeContext:
    def __init__(self, nodes: dict | None = None, stopping: bool = False):
        self.nodes = dict(nodes or {})
        self.tasker = _FakeTasker(stopping=stopping)
        self.get_node_calls: list[str] = []
        self.host_calls: list[tuple[str, object]] = []
        self.host_result = "HOST_RESULT"

    def get_node_data(self, entry: str):
        self.get_node_calls.append(entry)
        return self.nodes.get(entry)

    def override_pipeline(self, updates: dict):
        self.nodes.update(updates)
        return True

    def run_recognition(self, entry: str, image, pipeline_override=None):
        self.host_calls.append((entry, pipeline_override))
        return self.host_result


class _FakeWorker:
    def __init__(self, responses, *, close_ok: bool = True):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.close_ok = close_ok
        self.closed = False

    def recognize(self, entry, param, image, *, stop_check=None):
        self.calls.append((entry, param))
        if not self._responses:
            return "LOCAL_RESULT"
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self, timeout=None):
        if self.close_ok:
            self.closed = True
        return self.close_ok


class _FakeLogger:
    def __init__(self):
        self.debug_messages: list[str] = []
        self.warning_messages: list[tuple[str, object]] = []

    def debug(self, msg, *args):
        self.debug_messages.append(msg % args if args else str(msg))

    def warning(self, msg, variables=None):
        self.warning_messages.append((str(msg), variables))


def _make_app_dir(tmp: Path, *, langs: tuple[str, ...] = ("base", "kr")) -> Path:
    for lang in langs:
        (tmp / "resource" / lang / "model" / "ocr").mkdir(parents=True, exist_ok=True)
    return tmp


def _sample_image(w: int = 1280, h: int = 720) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_fake_maa_modules():
    class _FakeStatus:
        def __init__(self, code):
            self.succeeded = (code == 3000)

    fake_define = types.ModuleType("maa.define")
    fake_define.MaaInferenceDeviceEnum = types.SimpleNamespace(CPU=-2)
    fake_define.MaaInferenceExecutionProviderEnum = types.SimpleNamespace(CPU=1)
    fake_define.MaaResOptionEnum = types.SimpleNamespace(InferenceExecutionProvider=1, InferenceDevice=2)
    fake_define.MaaGlobalOptionEnum = types.SimpleNamespace(
        SaveDraw=1, SaveOnError=2, DebugMode=3, RecoImageRaw=4, RecoImageDraws=5, LogDir=6, StdoutLevel=7
    )
    fake_define.MaaLoggingLevel = ctypes.c_int32
    fake_define.Status = _FakeStatus
    fake_define.AlgorithmEnum = types.SimpleNamespace(OCR="OCR")
    fake_define.MaaActId = ctypes.c_uint64
    fake_define.MaaBool = ctypes.c_uint8
    fake_define.MaaNodeId = ctypes.c_uint64
    fake_define.MaaRecoId = ctypes.c_uint64
    fake_define.MaaSize = ctypes.c_uint64
    fake_define.MaaStatus = ctypes.c_int32
    fake_define.MaaTaskId = ctypes.c_uint64
    fake_define.OCRResult = dict
    fake_define.RecognitionDetail = dict

    fake_maa = types.ModuleType("maa")
    fake_maa.define = fake_define
    return {"maa": fake_maa, "maa.define": fake_define}


class LocalOcrRouterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.app_dir = _make_app_dir(Path(self._tmp.name), langs=("base", "kr", "en"))
        self.logger = _FakeLogger()

    def tearDown(self):
        self._tmp.cleanup()

    def _make_router(self, worker: _FakeWorker | None = None, **kwargs):
        factory = (lambda _model_dir: worker) if worker is not None else None
        kwargs.setdefault("enabled", True)
        router = local_ocr.LocalOcrRouter(self.app_dir, self.logger, worker_factory=factory, **kwargs)
        router.activate()
        return router

    def test_context_wrapper_idempotent_and_chains_real_recognition_context(self):
        worker = _FakeWorker(["LOCAL_CHAINED"])
        router = self._make_router(worker)
        raw = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20]}}}})
        wrapped = router.wrap_context(raw)
        self.assertIs(router.wrap_context(wrapped), wrapped)
        self.assertIsNone(router.wrap_context(None))

        reads = mock.Mock()
        outer = RealRecognitionContext(wrapped, reads)
        inner_raw = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20]}}}})
        chained = outer.for_callback(inner_raw)
        self.assertIsInstance(chained, RealRecognitionContext)
        self.assertEqual(chained.run_recognition("n", _sample_image()), "LOCAL_CHAINED")
        self.assertEqual(len(worker.calls), 1)
        self.assertEqual(inner_raw.host_calls, [])

    def test_small_roi_and_only_rec_route_to_local_cpu(self):
        worker = _FakeWorker(["LOCAL_1", "LOCAL_2"])
        router = self._make_router(worker, area_threshold=20_000)
        ctx = _FakeContext({
            "small_ocr": {"recognition": {"type": "OCR", "param": {"roi": [10, 20, 100, 50]}}},
            "large_only_rec": {
                "recognition": {"type": "OCR", "param": {"roi": [0, 0, 500, 500], "only_rec": True}}
            },
        })
        wrapped = router.wrap_context(ctx)
        img = _sample_image()

        self.assertEqual(wrapped.run_recognition("small_ocr", img), "LOCAL_1")
        self.assertEqual(wrapped.run_recognition("large_only_rec", img), "LOCAL_2")
        self.assertEqual(len(worker.calls), 2)
        self.assertEqual(ctx.host_calls, [])

    def test_large_det_rec_falls_back_to_host_mutually_exclusive_stats(self):
        worker = _FakeWorker(["LOCAL_1"])
        router = self._make_router(worker, area_threshold=20_000)
        ctx = _FakeContext({
            "large_det": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 300, 100]}}},
        })
        wrapped = router.wrap_context(ctx)
        img = _sample_image()

        for _ in range(4):
            self.assertEqual(wrapped.run_recognition("large_det", img), "HOST_RESULT")
        self.assertEqual(worker.calls, [])
        self.assertEqual(len(ctx.host_calls), 4)
        self.assertFalse(router.is_tripped)
        snap = router.stats_snapshot()
        self.assertEqual(snap["host_large_roi"][0], 4)
        self.assertNotIn("host_fallback", snap)
        self.assertNotIn("local_errors", snap)

    def test_synthetic_suffix_skips_get_node_data_but_leading_dunder_real_node_does_not(self):
        worker = _FakeWorker(["LOCAL_1", "LOCAL_2", "LOCAL_3", "LOCAL_4"])
        router = self._make_router(worker)
        ctx = _FakeContext({
            "__内部真实节点": {
                "enabled": False,
                "recognition": {"type": "OCR", "param": {"roi": [10, 10, 80, 30]}},
            },
            "星塔_钱包": {
                "recognition": {
                    "type": "OCR",
                    "param": {"roi": [10, 10, 80, 30], "roi_offset": [1, 2, 0, 0]},
                }
            },
        })
        wrapped = router.wrap_context(ctx)
        img = _sample_image()

        for suffix in ("__文字定位", "__数字重读", "__结算数字", "__结算数字重读"):
            synth = "星塔_钱包" + suffix
            self.assertTrue(
                wrapped.run_recognition(
                    synth,
                    img,
                    {synth: {"recognition": {"type": "OCR", "param": {"roi": [10, 10, 80, 30]}}}},
                ).startswith("LOCAL_")
            )
            self.assertNotIn(synth, ctx.get_node_calls)

        # Leading __ real pipeline node MUST still consult get_node_data and honor enabled=False
        res_leading = wrapped.run_recognition(
            "__内部真实节点",
            img,
            {"__内部真实节点": {"recognition": {"type": "OCR", "param": {"roi": [10, 10, 80, 30]}}}},
        )
        self.assertEqual(res_leading, "HOST_RESULT")
        self.assertIn("__内部真实节点", ctx.get_node_calls)

    def test_override_pipeline_invalidates_node_cache(self):
        worker = _FakeWorker(["LOCAL_1"])
        router = self._make_router(worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)
        img = _sample_image()

        self.assertEqual(wrapped.run_recognition("n", img), "LOCAL_1")
        wrapped.override_pipeline({"n": {"enabled": False, "recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        self.assertEqual(wrapped.run_recognition("n", img), "HOST_RESULT")

    def test_unsupported_ocr_options_fall_back_to_host(self):
        worker = _FakeWorker([])
        router = self._make_router(worker)
        cases = {
            "disabled_node": {"enabled": False, "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20]}}},
            "inverse_node": {"inverse": True, "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20]}}},
            "color_filter_node": {
                "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20], "color_filter": "node_a"}}
            },
            "custom_model_node": {
                "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20], "model": "other"}}
            },
            "custom_engine_node": {
                "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20], "engine": "Paddle"}}
            },
            "condition_node": {
                "recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20], "condition": "x"}}
            },
            "template_node": {"recognition": {"type": "TemplateMatch", "param": {"roi": [0, 0, 50, 20]}}},
            "string_roi_node": {"recognition": {"type": "OCR", "param": {"roi": "prev_node"}}},
            "unknown_key_node": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 50, 20], "mystery": 1}}},
        }
        ctx = _FakeContext(cases)
        wrapped = router.wrap_context(ctx)
        img = _sample_image()
        for name in cases:
            self.assertEqual(wrapped.run_recognition(name, img), "HOST_RESULT")
        self.assertEqual(worker.calls, [])
        self.assertEqual(len(ctx.host_calls), len(cases))

    def test_circuit_breaker_trips_after_three_failures_and_resets_on_activate(self):
        worker = _FakeWorker([None, RuntimeError("boom"), None, "AFTER_RESET"])
        router = self._make_router(worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)
        img = _sample_image()

        for _ in range(4):
            self.assertEqual(wrapped.run_recognition("n", img), "HOST_RESULT")
        self.assertEqual(len(worker.calls), 3)
        self.assertTrue(router.is_tripped)
        self.assertTrue(
            any(
                msg == "$agent.custom.action.climb_tower_neural.hybrid_accel_tripped"
                for msg, _ in self.logger.warning_messages
            )
        )

        router.activate()
        self.assertFalse(router.is_tripped)
        self.assertEqual(wrapped.run_recognition("n", img), "AFTER_RESET")

    def test_stopping_context_bypasses_local_ocr_without_failure(self):
        worker = _FakeWorker(["LOCAL"])
        router = self._make_router(worker)
        ctx = _FakeContext(
            {"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}},
            stopping=True,
        )
        wrapped = router.wrap_context(ctx)
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertEqual(worker.calls, [])
        self.assertNotIn("local_errors", router.stats_snapshot())

    def test_language_model_dir_selection_prefers_lang_dir_and_falls_back_to_base(self):
        seen_dirs: list[Path] = []
        worker = _FakeWorker(["LOCAL_KR", "LOCAL_EN", "LOCAL_TW"])
        router = local_ocr.LocalOcrRouter(
            self.app_dir,
            self.logger,
            worker_factory=lambda d: (seen_dirs.append(d), worker)[1],
        )
        img = _sample_image()
        for lang, expected_subdir in (("kr", "kr"), ("en", "en"), ("tw", "base")):
            router.activate(enabled=True)
            ctx = _FakeContext({
                "星塔_节点_进行对话选择_agent": {"attach": {"lang_type": lang}},
                "n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}},
            })
            router.wrap_context(ctx).run_recognition("n", img)
            self.assertEqual(seen_dirs[-1], self.app_dir / "resource" / expected_subdir / "model" / "ocr")

    def test_model_switch_preserves_worker_and_falls_back_when_close_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            base_ocr = app_dir / "resource" / "base" / "model" / "ocr"
            tw_ocr = app_dir / "resource" / "tw" / "model" / "ocr"
            base_ocr.mkdir(parents=True)
            tw_ocr.mkdir(parents=True)

            logger = _FakeLogger()
            router = local_ocr.LocalOcrRouter(app_dir, logger)
            router.activate(enabled=True)
            old_worker = _FakeWorker([])
            old_worker.close = lambda timeout=None: False
            router._worker = old_worker
            router._model_dir = base_ocr
            router._logged_ready = True

            worker = router._ensure_worker(tw_ocr)

            self.assertIsNone(worker)
            self.assertIs(router._worker, old_worker)
            self.assertEqual(router._model_dir, base_ocr)
            self.assertTrue(router._logged_ready)

    def test_close_does_not_cleanup_fw_when_worker_refuses_close(self):
        busy_worker = _FakeWorker(["LOCAL"], close_ok=False)
        router = self._make_router(busy_worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        router.wrap_context(ctx).run_recognition("n", _sample_image())
        fw_mock = mock.Mock()
        router._fw = fw_mock

        self.assertFalse(router.close(timeout=0.05))
        fw_mock.cleanup.assert_not_called()

        busy_worker.close_ok = True
        self.assertTrue(router.close(timeout=0.05))
        fw_mock.cleanup.assert_called_once()
        self.assertIsNone(router._fw)

    def test_deactivate_logs_debug_summary_and_disables_routing(self):
        worker = _FakeWorker(["LOCAL_OK"])
        router = self._make_router(worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "LOCAL_OK")

        router.deactivate()
        self.assertTrue(any("local_cpu=1" in msg for msg in self.logger.debug_messages))
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertEqual(len(worker.calls), 1)

    def test_disabled_by_default_and_controlled_by_task_option_and_env(self):
        worker = _FakeWorker(["LOCAL_TASK", "LOCAL_ENV"])
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAA_LOCAL_OCR", None)
            router = local_ocr.LocalOcrRouter(
                self.app_dir,
                self.logger,
                worker_factory=lambda _d: worker,
            )
            self.assertFalse(router.enabled)
            router.activate()
            self.assertFalse(router.enabled)
            wrapped = router.wrap_context(ctx)
            self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
            self.assertEqual(worker.calls, [])

            router.activate(enabled=True)
            self.assertTrue(router.enabled)
            self.assertEqual(wrapped.run_recognition("n", _sample_image()), "LOCAL_TASK")
            self.assertEqual(len(worker.calls), 1)

            router.deactivate()
            self.assertFalse(router.enabled)

            with mock.patch.dict(os.environ, {"MAA_LOCAL_OCR": "0"}):
                router.activate(enabled=True)
                self.assertFalse(router.enabled)
                self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
                self.assertEqual(len(worker.calls), 1)

            with mock.patch.dict(os.environ, {"MAA_LOCAL_OCR": "1"}):
                router.activate(enabled=False)
                self.assertTrue(router.enabled)
                self.assertEqual(wrapped.run_recognition("n", _sample_image()), "LOCAL_ENV")
                self.assertEqual(len(worker.calls), 2)

    def test_task_interface_defines_hybrid_accel_switch_default_off(self):
        import json

        task_cfg = json.loads(
            (REPO_ROOT / "assets" / "interface" / "tasks" / "climb_tower_neural.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIn("神经网络爬塔_混合加速", task_cfg["task"][0]["option"])
        opt = task_cfg["option"]["神经网络爬塔_混合加速"]
        self.assertEqual(opt["type"], "switch")
        self.assertEqual(opt["default_case"], "No")
        cases = {c["name"]: c["pipeline_override"]["星塔_神经网络_运行环境"]["attach"]["local_ocr"] for c in opt["cases"]}
        self.assertEqual(cases, {"No": False, "Yes": True})

    def test_effective_roi_area_handles_zero_and_negative_coords(self):
        self.assertEqual(local_ocr._effective_roi_area([0, 0, 0, 0], None, 100, 50), 5000)
        self.assertEqual(local_ocr._effective_roi_area([-20, -10, 20, 10], None, 100, 50), 200)
        self.assertEqual(local_ocr._effective_roi_area([50, 50, -10, -20], None, 100, 50), 200)
        self.assertEqual(local_ocr._effective_roi_area([10, 10, 20, 20], [5, 5, 10, 10], 100, 50), 900)

    def test_log_dir_option_failure_cleans_up_temp_dir_and_raises(self):
        fake_lib = mock.Mock()
        fake_lib.MaaGlobalSetOption.side_effect = lambda opt, *_a: 0 if opt == 6 else 1
        with mock.patch.dict(sys.modules, _make_fake_maa_modules()):
            fw = object.__new__(local_ocr._NativeMaaFramework)
            fw.lib = fake_lib
            fw._log_dir = None
            with self.assertRaises(RuntimeError):
                fw._configure_local_globals()
            self.assertIsNone(fw._log_dir)

    def test_worker_watchdog_handles_stop_check_exception_and_real_timeout(self):
        """Watchdog survives stop_check exceptions and stops hung calls on deadline expiry."""
        stop_called = threading.Event()

        class _FakeLib:
            def __init__(self):
                self.destroyed = []

            def MaaResourceCreate(self): return 1
            def MaaResourceSetOption(self, *_a): return 1
            def MaaResourcePostOcrModel(self, *_a): return 10
            def MaaResourceWait(self, *_a): return 3000
            def MaaResourceLoaded(self, *_a): return 1
            def MaaTaskerCreate(self): return 2
            def MaaTaskerBindResource(self, *_a): return 1
            def MaaImageBufferCreate(self): return 3
            def MaaImageListBufferCreate(self): return 4
            def MaaStringBufferCreate(self): return 5
            def MaaRectCreate(self): return 6
            def MaaImageBufferSetRawData(self, *_a): return 1
            def MaaTaskerPostRecognition(self, *_a): return 99
            def MaaTaskerClearCache(self, *_a): return 1

            def MaaTaskerWait(self, _tasker, _tid):
                stop_called.wait(timeout=2.0)
                return 4000

            def MaaTaskerPostStop(self, _tasker):
                stop_called.set()
                return 100

            def MaaTaskerDestroy(self, h): self.destroyed.append(("tasker", h))
            def MaaResourceDestroy(self, h): self.destroyed.append(("res", h))
            def MaaImageBufferDestroy(self, h): self.destroyed.append(("img", h))
            def MaaImageListBufferDestroy(self, h): self.destroyed.append(("imglist", h))
            def MaaStringBufferDestroy(self, h): self.destroyed.append(("str", h))
            def MaaRectDestroy(self, h): self.destroyed.append(("rect", h))

        fake_fw = types.SimpleNamespace(lib=_FakeLib())
        with mock.patch.dict(sys.modules, _make_fake_maa_modules()):
            worker = local_ocr._LocalOcrWorker(
                fake_fw,
                self.app_dir / "resource" / "base" / "model" / "ocr",
                timeout_s=0.01,
            )
            try:
                def bad_stop_check():
                    raise RuntimeError("transient IPC error")

                res = worker.recognize("n", {"roi": [0, 0, 10, 10]}, _sample_image(20, 20), stop_check=bad_stop_check)
                self.assertIsNone(res)
                self.assertTrue(stop_called.is_set())
                self.assertTrue(worker.watchdog_alive)
            finally:
                self.assertTrue(worker.close())
                self.assertFalse(worker.watchdog_alive)
                self.assertTrue(any(kind == "tasker" for kind, _ in fake_fw.lib.destroyed))


if __name__ == "__main__":
    unittest.main()
