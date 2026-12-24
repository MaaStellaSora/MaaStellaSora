"""Pipeline operations and numeric evidence for the neural tower task."""
from collections.abc import Callable
from contextvars import Context as CallbackContext, copy_context
from dataclasses import dataclass, field
from itertools import count

from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.define import ActionEnum

from custom.interactor_template import Interactor as BaseInteractor
from utils import logger as logger_module
from .ocr_number import DECIMAL_AMOUNT, assess_amount


_operations = {}
_operation_ids = count()
FRAME_RECOGNITION = "stella_value_frame_observation"
PIPELINE_ACTION = "stella_value_pipeline_action"
WALLET_NODE = "星塔_神经网络_识别当前金币"


@dataclass
class _ObservedOperation:
    bind_context: Callable[[Context], Context]
    observers: dict[str, Callable]
    actions: dict[str, Callable[[Context], bool]]
    polling: bool
    scope: CallbackContext = field(default_factory=copy_context)
    result: object = None
    error: Exception | None = None

    def call(self, scope, callbacks, node, context, *args):
        try:
            return scope.run(callbacks[node], self.bind_context(context), *args)
        except Exception as error:
            self.error = error
            return None


class FrameObservation(CustomRecognition):
    """Analyze the frame supplied by the Pipeline recognition loop."""

    def analyze(self, context, argv):
        if context.tasker.stopping:
            return None
        operation = _operations[int(argv.custom_recognition_param)]
        polling = operation.polling
        result = None
        if operation.error is None:
            result = operation.call(operation.scope, operation.observers, argv.node_name, context, argv.image)
        # An error can release a read-only poll. Other recognitions may lead to input.
        if operation.error is not None:
            return [0, 0, 1, 1] if polling else None
        if result is not None and not context.tasker.stopping:
            if polling:
                operation.result = result
                return [0, 0, 1, 1]
            return result
        return None


class PipelineAction(CustomAction):
    """Run an action bound to this invocation of the Pipeline graph."""

    def run(self, context, argv):
        if context.tasker.stopping:
            return False
        operation = _operations[int(argv.custom_action_param)]
        return bool(operation.call(operation.scope.copy(), operation.actions, argv.node_name, context))


def _callback_context(context):
    return context


def _run_observed_task(context, entry, observers, overrides, *, actions=None, polling=False):
    if context.tasker.stopping:
        return None, None
    slot = next(_operation_ids)
    # The optional research wrapper records this callback's recognitions
    # against the same read scope while using the native child Context.
    bind_context = context.for_callback if hasattr(type(context), "for_callback") else _callback_context
    operation = _ObservedOperation(bind_context, observers, actions or {}, polling)
    override = dict(overrides or {})
    recognition = {"type": "Custom", "param": {
        "custom_recognition": FRAME_RECOGNITION, "custom_recognition_param": slot,
    }}
    for node in observers:
        override[node] = {**override.get(node, {}), "recognition": recognition}
    action = {"type": "Custom", "param": {
        "custom_action": PIPELINE_ACTION, "custom_action_param": slot,
    }}
    for node in operation.actions:
        override[node] = {**override.get(node, {}), "action": action}
    _operations[slot] = operation
    try:
        result = context.run_task(entry, override)
        if operation.error is not None:
            raise operation.error
        return result, operation.result
    finally:
        del _operations[slot]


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
    logger_module.get_logger(__name__).debug("未确认操作的末次执行记录 %s", step)
    return step


class Interactor(BaseInteractor):
    """Extend the stock interactor only for this task's frames and evidence."""

    def __init__(self, context, *, on_wallet=None):
        super().__init__(context)
        self._on_wallet = on_wallet

    @staticmethod
    def capture(context: Context):
        """由 Pipeline 截取一帧，沿用框架的画面尺寸与坐标。"""
        return Interactor.observe_frame(context, "星塔_神经网络_交互_等待", lambda _, image: image)

    @staticmethod
    def observe_frame(context, entry, observe):
        """Bind a read-only observation to the selected Pipeline entry."""
        frame = "星塔_神经网络_交互_观察"
        _, result = _run_observed_task(context, entry, {frame: observe},
                                     None, polling=True)
        return None if context.tasker.stopping else result

    @staticmethod
    def run_observed_task(context, entry, observers, *, actions=None, overrides=None):
        """Return native task status; accepted UI evidence belongs to the operation."""
        result, _ = _run_observed_task(context, entry, observers, overrides, actions=actions)
        return result

    def screenshot(self):
        """截图并保存到self.image"""
        self.image = self.capture(self.context)
        return self.image

    def get_current_coin(self, *, roi=None):
        self.wallet_regions = None
        return self._read_number(WALLET_NODE, roi=roi)

    def _located_wallet_number(self, node_name, params):
        source_roi = list(params["roi"])
        locator_node = node_name + "__文字定位"
        locator = self.context.run_recognition(locator_node, self.image, {
            locator_node: {"recognition": {"type": "OCR", "param": dict(params,
                roi=source_roi, only_rec=False, replace=[], threshold=0., expected=[".*"])}}})
        self._number_locator_observed = tuple((row.text, row.score) for row in locator.all_results) if locator else ()
        boxes = [row.box for row in locator.all_results
                 if tuple(row.box) != tuple(source_roi) and row.box[2] > 0 and row.box[3] > 0] if locator else []
        if not boxes:
            digit_node = "星塔_神经网络_定位钱包数字"
            digits = self.context.run_recognition(digit_node, self.image, {
                digit_node: {"recognition": {"param": {"roi": source_roi}}}})
            boxes = [row.box for row in digits.filtered_results] if digits and digits.hit else []
        amount_roi = source_roi
        if boxes:
            left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
            right, bottom = max(box[0] + box[2] for box in boxes), max(box[1] + box[3] for box in boxes)
            padding = max(2, (bottom - top) // 4)
            x, y, width, height = source_roi
            left, top = max(x, left - padding), max(y, top - padding)
            right, bottom = min(x + width, right + padding), min(y + height, bottom + padding)
            amount_roi = [left, top, right - left, bottom - top]
        result = self.context.run_recognition(node_name, self.image, {
            node_name: {"recognition": {"type": "OCR", "param": dict(params,
                roi=amount_roi, only_rec=True, replace=[], threshold=.85,
                expected=["^" + DECIMAL_AMOUNT.pattern + "$"])}}})
        self.wallet_regions = dict(locator_roi=source_roi, boxes=[list(box) for box in boxes],
            locator_text=[text for text, _ in self._number_locator_observed],
            amount_roi=amount_roi, amount_text=[row.text for row in result.all_results] if result else [])
        return result

    def _number_attempts(self, node_name, params, locate_first):
        if not (node_name == WALLET_NODE and locate_first):
            yield self.context.run_recognition(node_name, self.image)
        if not self.context.tasker.stopping and node_name == WALLET_NODE:
            yield self._located_wallet_number(node_name, params)
        if self.context.tasker.stopping:
            return
        source_roi = list(params["roi"])
        retry_node = node_name + "__数字重读"
        # 独立节点保证重读参数不会改变后续原节点的 only_rec、ROI 或 replace。
        only_rec = not params.get("only_rec", False)
        retry_params = dict(params, roi=source_roi, only_rec=only_rec, replace=[], threshold=self._number_minimum,
                            expected=["^" + DECIMAL_AMOUNT.pattern + "$"])
        yield self.context.run_recognition(retry_node, self.image, {
            retry_node: {"recognition": {"type": "OCR", "param": retry_params}}})

    def _read_number(self, node_name: str, *, roi=None) -> int:
        """只在未读清时重读；同一画面已读到的不同金额不能靠重试覆盖。"""
        node = self.context.get_node_data(node_name) or {}
        params = dict(node.get("recognition", {}).get("param", {}))
        if roi is not None:
            params["roi"] = roi
        attach = node.get("attach", {})
        self._number_minimum = .85 if attach.get("strict_number_reading") else params.get("threshold", .3)
        self._number_locator_observed = ()
        status, conflicts, observed_detail = "missing", (), None
        for detail in self._number_attempts(node_name, params, attach.get("wallet_text_locator")):
            if detail is None:
                continue
            observed_detail = detail
            value, status, conflicts = assess_amount(
                (row.text for row in detail.filtered_results if row.score >= self._number_minimum) if detail.hit else (),
                tuple((row.text, row.score) for row in detail.all_results) + self._number_locator_observed)
            if value is not None:
                self._publish_wallet(node_name, value, status, conflicts, detail)
                return value
            if status == "conflict":
                break
        self._publish_wallet(node_name, None, status, conflicts, observed_detail)
        return -1

    def _publish_wallet(self, node_name, coin, status, conflicts, detail):
        """Publish the existing read's result without another recognition pass."""
        if node_name != WALLET_NODE or self._on_wallet is None:
            return
        observation = dict(coin=coin, coin_complete=coin is not None,
                           recognition_status=status, conflicts=list(conflicts),
                           native_reco_id=getattr(detail, "reco_id", None))
        if coin is None:
            values = [row.text for row in detail.all_results] if detail is not None else []
            values.extend(text for text, _ in self._number_locator_observed)
            if values:
                observation["unresolved_values"] = list(dict.fromkeys(values))
        self._on_wallet(observation)
