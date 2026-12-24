"""Bind Python observers and actions to one run of a Pipeline graph."""
from contextvars import Context as CallbackScope, copy_context
from dataclasses import dataclass, field
from itertools import count

from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.define import ActionEnum

from utils import logger as logger_module

logger = logger_module.get_logger(__name__)

FRAME_RECOGNITION = "stella_value_frame_observation"
PIPELINE_ACTION = "stella_value_pipeline_action"
HIT = [0, 0, 1, 1]  # Selects a branch; the graph never clicks this box.

_invocations = {}
_invocation_ids = count()


@dataclass
class _Invocation:
    """The callbacks of one run_task call, reached on whichever thread Maa uses."""
    parent: Context
    observers: dict
    actions: dict
    scope: CallbackScope = field(default_factory=copy_context)
    error: Exception | None = None

    def call(self, callback, context, *frame):
        # The research view records nested reads against the scope that opened the graph.
        if hasattr(type(self.parent), "for_callback"):
            context = self.parent.for_callback(context)
        try:
            return self.scope.copy().run(callback, context, *frame)
        except Exception as error:
            self.error = error
            return None


class FrameObservation(CustomRecognition):
    """Analyze the frame supplied by the Pipeline recognition loop."""

    def analyze(self, context, argv):
        if context.tasker.stopping:
            return None
        invocation = _invocations[int(argv.custom_recognition_param)]
        # A hit can lead to input, so a graph with a failed read never hits again.
        if invocation.error is not None:
            return None
        result = invocation.call(invocation.observers[argv.node_name], context, argv.image)
        return None if context.tasker.stopping else result


class PipelineAction(CustomAction):
    """Run an action bound to this run of the Pipeline graph."""

    def run(self, context, argv):
        if context.tasker.stopping:
            return False
        invocation = _invocations[int(argv.custom_action_param)]
        return bool(invocation.call(invocation.actions[argv.node_name], context))


def run_observed_task(context, entry, observers, *, actions=None, overrides=None):
    """Return native task status; accepted UI evidence belongs to the caller."""
    if context.tasker.stopping:
        return None
    slot = next(_invocation_ids)
    invocation = _Invocation(context, observers, actions or {})
    override = dict(overrides or {})
    for node in observers:
        override[node] = {**override.get(node, {}), "recognition": {"type": "Custom", "param": {
            "custom_recognition": FRAME_RECOGNITION, "custom_recognition_param": slot}}}
    for node in invocation.actions:
        override[node] = {**override.get(node, {}), "action": {"type": "Custom", "param": {
            "custom_action": PIPELINE_ACTION, "custom_action_param": slot}}}
    _invocations[slot] = invocation
    try:
        task = context.run_task(entry, override)
    finally:
        del _invocations[slot]
    if invocation.error is not None:
        raise invocation.error
    return task


def observe_frame(context, entry, observe):
    """Return the first value a read-only observer accepts before the entry times out."""
    result = error = None

    def accept(context, image):
        nonlocal result, error
        try:
            result = observe(context, image)
        except Exception as caught:
            # No input follows this node, so a failed read can end the wait at once.
            error = caught
        return HIT if error is not None or result is not None else None

    run_observed_task(context, entry, {"星塔_神经网络_交互_观察": accept})
    if error is not None:
        raise error
    return None if context.tasker.stopping else result


def capture(context):
    """由 Pipeline 截取一帧，沿用框架的画面尺寸与坐标。"""
    return observe_frame(context, "星塔_神经网络_交互_等待", lambda _, image: image)


def read_until(context, observe, *, initial_image=None, anchor=None):
    """Trust the caller's initial frame. Check the page on every Pipeline reread."""
    if context.tasker.stopping:
        return None
    if initial_image is not None:
        result = observe(context, initial_image)
        if context.tasker.stopping or result is not None:
            return None if context.tasker.stopping else result

    def reread(context, image):
        if anchor is not None:
            page = context.run_recognition(anchor, image)
            if not page or not page.hit:
                return None
        return observe(context, image)

    return observe_frame(context, "星塔_神经网络_交互_重读", reread)


def with_frame_context(reader, callback):
    """Point a stateful reader at the callback's own Context and, for an observer, its frame."""
    def bound(context, *frame):
        parent, reader.context = reader.context, context
        if frame:
            reader.image, = frame
        try:
            return callback(*frame)
        finally:
            reader.context = parent
    return bound


def failed_pipeline_step(context, task, **checkpoints):
    """Collect named Pipeline milestones on failure, separately from executed clicks."""
    step = {}
    reached = dict.fromkeys(checkpoints, False)
    for node_id in reversed(task.node_id_list if task else ()):
        node = context.tasker.get_node_detail(node_id)
        # A timed-out recognition can append an unnamed, actionless node.
        if not node or not node.name:
            continue
        if not step:
            step.update(last_node=node.name, node_completed=node.completed)
        for key, name in checkpoints.items():
            if node.name == name:
                reached[key] = True
        if "last_click" not in step and node.action and node.action.action == ActionEnum.Click:
            step.update(last_click=node.name, click_succeeded=node.action.success)
        if "last_click" in step and all(reached.values()):
            break
    step.update(reached)
    logger.debug("未确认操作的末次执行记录 %s", step)
    return step
