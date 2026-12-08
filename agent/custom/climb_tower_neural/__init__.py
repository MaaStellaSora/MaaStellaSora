"""Register lightweight callbacks; initialize the optional strategy on first use."""
import json
from pathlib import Path

_runtime = None
_task_sink = None
_lazy_callbacks = {}
_runtime_callbacks = {}
TASK_ENTRY = "星塔_神经网络_入口"


class RuntimeCallback:
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime


def register():
    global _runtime
    if _runtime is None:
        from .maa_hook import ValueModelRuntime
        module_dir = Path(__file__).resolve().parent
        _runtime = ValueModelRuntime(module_dir, module_dir.parents[2])
        _register_runtime_callbacks(_runtime)
    return _runtime


def register_lazy_callbacks():
    """Keep ordinary tasks independent of the optional strategy and model."""
    try:
        _register_lazy_callbacks()
    except Exception:
        if _runtime_is_available():
            raise


def _register_lazy_callbacks():
    global _task_sink
    from maa.agent.agent_server import AgentServer
    from maa.custom_action import CustomAction
    from maa.custom_recognition import CustomRecognition
    from maa.tasker import TaskerEventSink
    from .interactor import FRAME_RECOGNITION, PIPELINE_ACTION, FrameObservation, PipelineAction
    from .shop_ui.purchase import SHOP_PRICE_RECOGNITION, ShopItemPrice

    def register_lazy_action(name):
        @AgentServer.custom_action(name)
        class LazyAction(CustomAction):
            def run(self, context, argv):
                runtime = _load_supported_runtime()
                if runtime is None:
                    return False
                return _runtime_callbacks[name].run(context, argv)

        return LazyAction

    def register_lazy_recognition(name):
        @AgentServer.custom_recognition(name)
        class LazyRecognition(CustomRecognition):
            def analyze(self, context, argv):
                runtime = _load_supported_runtime()
                if runtime is None:
                    return CustomRecognition.AnalyzeResult(box=None, detail={})
                return _runtime_callbacks[name].analyze(context, argv)

        return LazyRecognition

    class LazyTaskSink(TaskerEventSink):
        """Remember the first task's start before its preparation loads the runtime."""
        current = None
        delegate = None

        def on_raw_notification(self, tasker, msg, details):
            if self.delegate is not None:
                self.delegate.on_raw_notification(tasker, msg, details)
            elif msg == "Tasker.Task.Starting":
                self.current = (tasker, msg, dict(details)) if details.get("entry") == TASK_ENTRY else None
            elif (msg in ("Tasker.Task.Succeeded", "Tasker.Task.Failed")
                  and self.current and details.get("task_id") == self.current[2].get("task_id")):
                self.current = None

    bindings = json.loads((Path(__file__).parent / "agent_bindings.json").read_text(encoding="utf-8"))
    for binding in bindings["actions"]:
        name = binding["name"]
        _lazy_callbacks[name] = register_lazy_action(name)
    for binding in bindings["recognitions"]:
        name = binding["name"]
        _lazy_callbacks[name] = register_lazy_recognition(name)
    AgentServer.custom_recognition(FRAME_RECOGNITION)(FrameObservation)
    AgentServer.custom_action(PIPELINE_ACTION)(PipelineAction)
    # Maa exchanges the available names when the client connects. A shop may be
    # hours after that handshake; publish its price reader before loading any model.
    AgentServer.custom_recognition(SHOP_PRICE_RECOGNITION)(ShopItemPrice)
    _task_sink = LazyTaskSink()
    AgentServer.add_tasker_sink(_task_sink)


def _register_runtime_callbacks(runtime):
    from maa.agent.agent_server import AgentServer
    from utils.logger import get_logger
    from . import agent_callbacks
    from .sampling_events import TowerContextSink, TowerTaskSink

    runtime.ui_logs.attach(get_logger("custom"))
    bindings = json.loads((runtime.root / "agent_bindings.json").read_text(encoding="utf-8"))
    for kind, attach in (
        ("actions", AgentServer.register_custom_action),
        ("recognitions", AgentServer.register_custom_recognition),
    ):
        for binding in bindings[kind]:
            name = binding["name"]
            callback = getattr(agent_callbacks, binding["handler"])(runtime)
            _runtime_callbacks[name] = callback
            if name not in _lazy_callbacks and not attach(name, callback):
                raise RuntimeError(f"无法注册神经网络节点：{name}")
    AgentServer.add_context_sink(TowerContextSink(runtime.collector))
    _register_task_sink(TowerTaskSink(runtime))
    runtime.logger.debug("[神经网络] 独立 Agent 节点已注册；每次任务读取一次游戏当前预设。")


def _load_supported_runtime():
    if _runtime is not None:
        return _runtime
    if _runtime_is_available():
        return register()
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.error("$agent.custom.action.climb_tower_neural.unsupported_runtime")
    return None


def _runtime_is_available():
    module_dir = Path(__file__).resolve().parent
    metadata_path = module_dir / "model.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checkpoint = Path(metadata["checkpoint"])
    except (OSError, ValueError, KeyError, TypeError):
        return True
    if checkpoint.is_absolute():
        return True
    checkpoint_path = (module_dir / checkpoint).resolve()
    try:
        checkpoint_path.relative_to(module_dir)
    except ValueError:
        return True
    return checkpoint_path.is_file()


def _register_task_sink(sink):
    from maa.agent.agent_server import AgentServer
    if _task_sink is None:
        AgentServer.add_tasker_sink(sink)
    else:
        _task_sink.delegate = sink
        if _task_sink.current:
            sink.on_raw_notification(*_task_sink.current)
            _task_sink.current = None
