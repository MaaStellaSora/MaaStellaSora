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

    def debug(self, msg, *args, **_kwargs):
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
    fake_define.MaaResOptionEnum = types.SimpleNamespace(InferenceDevice=1, InferenceExecutionProvider=2)
    fake_define.MaaGlobalOptionEnum = types.SimpleNamespace(
        LogDir=1, SaveDraw=2, StdoutLevel=4, DebugMode=6, SaveOnError=7, RecoImageRaw=10, RecoImageDraws=11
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
    class _FakeOCRResult:
        def __init__(self, *, box, text, score):
            self.box = box
            self.text = text
            self.score = score

    class _FakeRecognitionDetail:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_define.OCRResult = _FakeOCRResult
    fake_define.RecognitionDetail = _FakeRecognitionDetail

    fake_maa = types.ModuleType("maa")
    fake_maa.define = fake_define
    return {"maa": fake_maa, "maa.define": fake_define}


class LocalOcrRouterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.app_dir = _make_app_dir(Path(self._tmp.name).resolve(), langs=("base", "kr", "en"))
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
            app_dir = Path(tmp).resolve()
            base_ocr = app_dir / "resource" / "base" / "model" / "ocr"
            tw_ocr = app_dir / "resource" / "tw" / "model" / "ocr"
            base_ocr.mkdir(parents=True)
            tw_ocr.mkdir(parents=True)

            created_dirs = []
            close_timeouts = []
            old_worker = _FakeWorker(["BASE_OK"], close_ok=False)
            orig_close = old_worker.close

            def track_close(timeout=None):
                close_timeouts.append(timeout)
                return orig_close(timeout=timeout)

            old_worker.close = track_close

            def factory(model_dir):
                created_dirs.append(model_dir)
                return old_worker

            router = local_ocr.LocalOcrRouter(app_dir, self.logger, worker_factory=factory)
            router.activate(enabled=True)
            base_nodes = {
                "n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}},
                "星塔_节点_进行对话选择_agent": {"attach": {"lang_type": "cn"}},
            }
            tw_nodes = {
                "n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}},
                "星塔_节点_进行对话选择_agent": {"attach": {"lang_type": "tw"}},
            }

            ctx_cn = _FakeContext(base_nodes)
            self.assertEqual(router.wrap_context(ctx_cn).run_recognition("n", _sample_image()), "BASE_OK")

            router.activate(enabled=True)
            ctx_tw = _FakeContext(tw_nodes)
            self.assertEqual(router.wrap_context(ctx_tw).run_recognition("n", _sample_image()), "HOST_RESULT")
            self.assertEqual(router.wrap_context(ctx_tw).run_recognition("n", _sample_image()), "HOST_RESULT")
            self.assertEqual(created_dirs, [base_ocr])
            self.assertEqual(close_timeouts, [0.5])
            self.assertEqual(
                self.logger.warning_messages,
                [
                    (
                        "$agent.custom.action.climb_tower_neural.hybrid_accel_init_failed",
                        {"error": local_ocr._WORKER_CLOSE_TIMEOUT_MSG},
                    )
                ],
            )

    def test_close_does_not_cleanup_fw_when_worker_refuses_close(self):
        busy_worker = _FakeWorker(["LOCAL"], close_ok=False)
        fw_mock = mock.Mock()
        router = local_ocr.LocalOcrRouter(
            self.app_dir,
            self.logger,
            enabled=True,
            worker_factory=lambda _d: busy_worker,
            fw_factory=lambda: fw_mock,
        )
        router.activate()
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        router.wrap_context(ctx).run_recognition("n", _sample_image())

        self.assertFalse(router.close(timeout=0.05))
        fw_mock.cleanup.assert_not_called()

        busy_worker.close_ok = True
        self.assertTrue(router.close(timeout=0.05))
        fw_mock.cleanup.assert_called_once()
        self.assertTrue(router.close(timeout=0.05))
        fw_mock.cleanup.assert_called_once()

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

            with mock.patch.dict(os.environ, {"MAA_LOCAL_OCR": "garbage"}):
                router.activate(enabled=False)
                self.assertFalse(router.enabled)
                self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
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

    def test_log_dir_option_failure_cleans_up_temp_dir_and_leaves_globals_untouched(self):
        called_opts = []
        created_dirs = []
        fake_lib = mock.Mock()
        real_mkdtemp = tempfile.mkdtemp

        def tracking_mkdtemp(*args, **kwargs):
            d = real_mkdtemp(*args, **kwargs)
            created_dirs.append(Path(d))
            return d

        fake_mods = _make_fake_maa_modules()
        log_dir_opt = int(fake_mods["maa.define"].MaaGlobalOptionEnum.LogDir)

        def set_opt(opt, *_a):
            called_opts.append(int(opt))
            return 0 if int(opt) == log_dir_opt else 1

        fake_lib.MaaGlobalSetOption.side_effect = set_opt
        with mock.patch.dict(sys.modules, fake_mods):
            with mock.patch("ctypes.CDLL", return_value=fake_lib), mock.patch(
                "ctypes.WinDLL", return_value=fake_lib, create=True
            ), mock.patch("tempfile.mkdtemp", side_effect=tracking_mkdtemp), mock.patch.object(
                local_ocr._NativeMaaFramework, "_bind_api"
            ):
                with self.assertRaises(RuntimeError):
                    local_ocr._NativeMaaFramework(Path("fake_maa.dll"))
        self.assertEqual(called_opts, [log_dir_opt])
        self.assertEqual(len(created_dirs), 1)
        self.assertFalse(created_dirs[0].exists())

    def test_worker_watchdog_handles_stop_check_exception_and_real_timeout(self):
        """Watchdog survives stop_check exceptions and stops hung calls on deadline expiry."""
        stop_called = threading.Event()
        stop_check_invoked = threading.Event()
        premature_checked = threading.Event()
        premature_stop: list[bool] = []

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
                stop_check_invoked.wait(timeout=2.0)
                premature_stop.append(stop_called.is_set())
                premature_checked.set()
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
                timeout_s=0.15,
                logger=self.logger,
            )
            try:
                def bad_stop_check():
                    stop_check_invoked.set()
                    premature_checked.wait(timeout=2.0)
                    raise RuntimeError("transient IPC error")

                res = worker.recognize("n", {"roi": [0, 0, 10, 10]}, _sample_image(20, 20), stop_check=bad_stop_check)
                self.assertIsNone(res)
                self.assertTrue(stop_check_invoked.is_set())
                self.assertEqual(premature_stop, [False])
                self.assertTrue(stop_called.is_set())
                self.assertTrue(worker.watchdog_alive)
                self.assertTrue(any("watchdog stop_check" in m for m in self.logger.debug_messages))
            finally:
                self.assertTrue(worker.close())
                self.assertFalse(worker.watchdog_alive)
                self.assertTrue(any(kind == "tasker" for kind, _ in fake_fw.lib.destroyed))

    def test_worker_zero_timeout_still_honors_stop_check(self):
        stop_called = threading.Event()
        should_stop = threading.Event()
        first_poll = threading.Event()
        premature_stop: list[bool] = []

        class _FakeLib:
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
                first_poll.wait(timeout=2.0)
                premature_stop.append(stop_called.is_set())
                should_stop.set()
                stop_called.wait(timeout=2.0)
                return 4000

            def MaaTaskerPostStop(self, _tasker):
                stop_called.set()
                return 100

            def MaaTaskerDestroy(self, _h): pass
            def MaaResourceDestroy(self, _h): pass
            def MaaImageBufferDestroy(self, _h): pass
            def MaaImageListBufferDestroy(self, _h): pass
            def MaaStringBufferDestroy(self, _h): pass
            def MaaRectDestroy(self, _h): pass

        fake_fw = types.SimpleNamespace(lib=_FakeLib())
        with mock.patch.dict(sys.modules, _make_fake_maa_modules()):
            worker = local_ocr._LocalOcrWorker(
                fake_fw,
                self.app_dir / "resource" / "base" / "model" / "ocr",
                timeout_s=0.0,
            )
            try:
                def poll_stop():
                    first_poll.set()
                    return should_stop.is_set()

                res = worker.recognize(
                    "n",
                    {"roi": [0, 0, 10, 10]},
                    _sample_image(20, 20),
                    stop_check=poll_stop,
                )
                self.assertIsNone(res)
                self.assertEqual(premature_stop, [False])
                self.assertTrue(stop_called.is_set())
            finally:
                self.assertTrue(worker.close())

    def test_worker_recognize_happy_path_ignores_extra_json_fields(self):
        import json

        class _FakeLib:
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
            def MaaTaskerWait(self, _tasker, _tid): return 3000
            def MaaTaskerClearCache(self, *_a): return 1

            def MaaTaskerGetTaskDetail(self, _t, _tid, _entry, node_ids, size_ptr, _status):
                size_ptr._obj.value = 1
                if node_ids is not None:
                    node_ids[0] = 77
                return 1

            def MaaTaskerGetNodeDetail(self, _t, _nid, _name, reco_id_ptr, _act, _done):
                reco_id_ptr._obj.value = 88
                return 1

            def MaaTaskerGetRecognitionDetail(self, _t, _rid, _name, _algo, hit_ptr, *_rest):
                hit_ptr._obj.value = 1
                return 1

            def MaaTaskerDestroy(self, _h): pass
            def MaaResourceDestroy(self, _h): pass
            def MaaImageBufferDestroy(self, _h): pass
            def MaaImageListBufferDestroy(self, _h): pass
            def MaaStringBufferDestroy(self, _h): pass
            def MaaRectDestroy(self, _h): pass

        payload = json.dumps({
            "all": [{"box": [1, 2, 3, 4], "text": "Lv.5", "score": 0.98, "future_field": "ignored"}],
            "filtered": [{"box": [1, 2, 3, 4], "text": "Lv.5", "score": 0.98, "future_field": "ignored"}],
            "best": {"box": [1, 2, 3, 4], "text": "Lv.5", "score": 0.98, "future_field": "ignored"},
        })
        read_calls = [payload, "OCR"]

        class _FakeFw:
            lib = _FakeLib()
            def read_string_buffer(self, _h):
                return read_calls.pop(0)
            def read_rect_buffer(self, _h):
                return (1, 2, 3, 4)

        with mock.patch.dict(sys.modules, _make_fake_maa_modules()):
            worker = local_ocr._LocalOcrWorker(
                _FakeFw(),
                self.app_dir / "resource" / "base" / "model" / "ocr",
                timeout_s=1.0,
            )
            try:
                detail = worker.recognize("entry_ok", {"roi": [0, 0, 10, 10]}, _sample_image(20, 20))
                self.assertIsNotNone(detail)
                self.assertTrue(detail.hit)
                self.assertEqual(detail.name, "entry_ok")
                self.assertEqual(detail.box, (1, 2, 3, 4))
                self.assertEqual(detail.best_result.text, "Lv.5")
                self.assertEqual(detail.best_result.score, 0.98)
            finally:
                self.assertTrue(worker.close())

    def test_init_failure_disables_for_current_task_and_recovers_on_next_activate(self):
        attempts = []
        worker_ok = _FakeWorker(["RECOVERED"])

        def flaky_factory(_model_dir):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("transient init error")
            return worker_ok

        router = local_ocr.LocalOcrRouter(
            self.app_dir,
            self.logger,
            worker_factory=flaky_factory,
        )
        router.activate(enabled=True)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)

        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertFalse(router.enabled)
        self.assertEqual(len(self.logger.warning_messages), 1)
        self.assertEqual(
            self.logger.warning_messages[0][0],
            "$agent.custom.action.climb_tower_neural.hybrid_accel_init_failed",
        )
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(self.logger.warning_messages), 1)

        router.activate(enabled=True)
        self.assertTrue(router.enabled)
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "RECOVERED")
        self.assertEqual(len(attempts), 2)

    def test_stopped_worker_recovers_on_next_activate_without_tripping_breaker(self):
        old_worker = _FakeWorker(["FIRST"], close_ok=False)
        old_worker.is_stopped = False
        new_worker = _FakeWorker(["REBUILT"])
        created = [old_worker, new_worker]
        router = local_ocr.LocalOcrRouter(
            self.app_dir,
            self.logger,
            worker_factory=lambda _d: created.pop(0),
        )
        router.activate(enabled=True)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)

        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "FIRST")
        old_worker.is_stopped = True
        router.activate(enabled=True)
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertFalse(router.is_tripped)
        self.assertEqual(len(old_worker.calls), 1)
        self.assertEqual(
            self.logger.warning_messages,
            [
                (
                    "$agent.custom.action.climb_tower_neural.hybrid_accel_init_failed",
                    {"error": local_ocr._WORKER_CLOSE_TIMEOUT_MSG},
                )
            ],
        )

        old_worker.close_ok = True
        router.activate(enabled=True)
        self.assertEqual(wrapped.run_recognition("n", _sample_image()), "REBUILT")
        self.assertTrue(old_worker.closed)

    def test_host_get_node_data_error_falls_back_without_tripping_local_breaker(self):
        worker = _FakeWorker(["LOCAL_OK"])
        router = self._make_router(worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        ctx.get_node_data = mock.Mock(side_effect=RuntimeError("host rpc boom"))
        wrapped = router.wrap_context(ctx)

        for _ in range(4):
            self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertEqual(worker.calls, [])
        self.assertFalse(router.is_tripped)
        self.assertNotIn("local_errors", router.stats_snapshot())
        self.assertEqual(self.logger.warning_messages, [])

    def test_prepare_stage_error_falls_back_without_tripping_local_breaker(self):
        worker = _FakeWorker(["LOCAL_OK"])
        router = self._make_router(worker)
        ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
        wrapped = router.wrap_context(ctx)

        with mock.patch.object(router, "_resolve_model_dir", side_effect=OSError("stat failed")):
            for _ in range(4):
                self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
        self.assertEqual(worker.calls, [])
        self.assertFalse(router.is_tripped)
        self.assertNotIn("local_errors", router.stats_snapshot())
        self.assertEqual(self.logger.warning_messages, [])

    def test_missing_model_dir_disables_with_warning_once(self):
        with tempfile.TemporaryDirectory() as empty_tmp:
            router = local_ocr.LocalOcrRouter(Path(empty_tmp).resolve(), self.logger)
            router.activate(enabled=True)
            ctx = _FakeContext({"n": {"recognition": {"type": "OCR", "param": {"roi": [0, 0, 40, 20]}}}})
            wrapped = router.wrap_context(ctx)

            self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
            self.assertFalse(router.enabled)
            self.assertEqual(len(self.logger.warning_messages), 1)
            self.assertEqual(
                self.logger.warning_messages[0][0],
                "$agent.custom.action.climb_tower_neural.hybrid_accel_init_failed",
            )
            self.assertEqual(wrapped.run_recognition("n", _sample_image()), "HOST_RESULT")
            self.assertEqual(len(self.logger.warning_messages), 1)

    def test_agent_i18n_hybrid_accel_keys_and_preset_loaded_escape(self):
        import json

        i18n_dir = REPO_ROOT / "agent" / "agent_config" / "i18n"
        for locale in ("en_us", "ja_jp", "ko_kr", "zh_cn", "zh_hant"):
            raw = (i18n_dir / f"{locale}.json").read_text(encoding="utf-8")
            self.assertIn(r"\\u000a", raw, f"preset_loaded escape corrupted in {locale}.json")
            data = json.loads(raw)
            self.assertIn("agent.custom.action.climb_tower_neural.hybrid_accel_enabled", data)
            init_msg = data["agent.custom.action.climb_tower_neural.hybrid_accel_init_failed"]
            self.assertIn("{error}", init_msg)
            trip_msg = data["agent.custom.action.climb_tower_neural.hybrid_accel_tripped"]
            self.assertIn("{count}", trip_msg)
            self.assertIn("{reason}", trip_msg)


if __name__ == "__main__":
    unittest.main()
