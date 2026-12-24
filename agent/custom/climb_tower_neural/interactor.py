"""Wallet and number readings on one supplied frame."""
from custom.interactor_template import Interactor as BaseInteractor
from .ocr_number import DECIMAL_AMOUNT, assess_amount


WALLET_NODE = "星塔_神经网络_识别当前金币"


class Interactor(BaseInteractor):
    """Read amounts for this task and publish each wallet result once."""

    def __init__(self, context, *, on_wallet=None):
        super().__init__(context)
        self._on_wallet = on_wallet

    def get_current_coin(self, *, roi=None):
        self.wallet_regions = None
        return self.read_number(WALLET_NODE, roi=roi)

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

    def _number_attempts(self, node_name, params):
        if node_name != WALLET_NODE:
            yield self.context.run_recognition(node_name, self.image)
        elif not self.context.tasker.stopping:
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

    def read_number(self, node_name: str, *, roi=None) -> int:
        """只在未读清时重读；同一画面已读到的不同金额不能靠重试覆盖。"""
        node = self.context.get_node_data(node_name) or {}
        params = dict(node.get("recognition", {}).get("param", {}))
        if roi is not None:
            params["roi"] = roi
        strict = node.get("attach", {}).get("strict_number_reading")
        self._number_minimum = .85 if strict else params.get("threshold", .3)
        self._number_locator_observed = ()
        status, conflicts, observed_detail = "missing", (), None
        for detail in self._number_attempts(node_name, params):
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
                           recognition_status=status, conflicts=list(conflicts))
        if coin is None:
            values = [row.text for row in detail.all_results] if detail is not None else []
            values.extend(text for text, _ in self._number_locator_observed)
            if values:
                observation["unresolved_values"] = list(dict.fromkeys(values))
        self._on_wallet(observation)
