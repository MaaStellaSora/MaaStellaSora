"""Register lightweight callbacks; initialize the optional strategy on first use."""
import json
from pathlib import Path

_runtime = None
_task_sink = None
_runtime_callbacks = {}
TASK_ENTRY = "星塔_神经网络_入口"


class RuntimeCallback:
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime


def _bindings():
    return json.loads((Path(__file__).parent / "agent_bindings.json").read_text(encoding="utf-8"))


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
    from .sampling_events import TowerTaskSink
    from .ui_flow import FRAME_RECOGNITION, PIPELINE_ACTION, FrameObservation, PipelineAction

    def register_lazy_action(name):
        @AgentServer.custom_action(name)
        class LazyAction(CustomAction):
            def run(self, context, argv):
                runtime = _load_supported_runtime()
                if runtime is None:
                    return False
                return _runtime_callbacks[name].run(runtime.wrap_context(context), argv)

    def register_lazy_recognition(name):
        @AgentServer.custom_recognition(name)
        class LazyRecognition(CustomRecognition):
            def analyze(self, context, argv):
                runtime = _load_supported_runtime()
                if runtime is None:
                    return CustomRecognition.AnalyzeResult(box=None, detail={})
                return _runtime_callbacks[name].analyze(runtime.wrap_context(context), argv)

    bindings = _bindings()
    for binding in bindings["actions"]:
        register_lazy_action(binding["name"])
    for binding in bindings["recognitions"]:
        register_lazy_recognition(binding["name"])
    AgentServer.custom_recognition(FRAME_RECOGNITION)(FrameObservation)
    AgentServer.custom_action(PIPELINE_ACTION)(PipelineAction)
    _task_sink = TowerTaskSink()
    AgentServer.add_tasker_sink(_task_sink)


def _load_supported_runtime():
    """Build the runtime and its callbacks once, at the first neural node."""
    global _runtime
    if _runtime is not None:
        return _runtime
    from utils.logger import get_logger
    if not _runtime_is_available():
        get_logger(__name__).error("$agent.custom.action.climb_tower_neural.unsupported_runtime")
        return None
    from maa.agent.agent_server import AgentServer
    from . import agent_callbacks
    from .maa_hook import ValueModelRuntime
    from .sampling_events import TowerContextSink

    _runtime = ValueModelRuntime(Path(__file__).resolve().parents[3])
    _runtime.ui_logs.attach(get_logger("custom"))
    bindings = _bindings()
    for binding in (*bindings["actions"], *bindings["recognitions"]):
        _runtime_callbacks[binding["name"]] = getattr(agent_callbacks, binding["handler"])(_runtime)
    AgentServer.add_context_sink(TowerContextSink(_runtime.collector))
    _task_sink.runtime = _runtime
    _runtime.logger.debug("[神经网络] 独立 Agent 节点已注册；每次任务读取一次游戏当前预设。")
    return _runtime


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
