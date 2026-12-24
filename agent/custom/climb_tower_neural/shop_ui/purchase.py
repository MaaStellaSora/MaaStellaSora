"""Run one purchase: locate its price on the current frame, let the Pipeline click, keep its receipt."""
import json
from contextlib import contextmanager
from functools import cached_property

from custom.climb_tower.climb_tower_shop.context import ITEM_ROIS
from maa.custom_recognition import CustomRecognition

from .. import RuntimeCallback
from ..pages import classify
from ..purchase_evidence import purchase_wallet_evidence
from ..research_compaction import snapshot
from ..ui_flow import failed_pipeline_step
from .interactor import ShopInteractor
from .price import standard_price

DRINK_RETRY_NODE = "星塔_神经网络_商店_特饮货架补点"
DRINK_PURCHASE_NODE = "星塔_神经网络_商店_购买特饮"
NOTE_PURCHASE_NODE = "星塔_神经网络_商店_购买音符"


def purchase_override(item, node, **required):
    """Pass the chosen good to a node that already declares the price recognition and its click."""
    return {node: {"recognition": {"param": {"custom_recognition_param": {
        "roi": ITEM_ROIS[item.grid_num - 1]["price_roi"], "price": item.price,
        "internal_name": item.internal_name, "quantity": item.quantity, **required}}}}}


class PurchaseCapture:
    """Own one purchase's sampling and wallet result through exceptional exits."""
    def __init__(self, item, operation_id, wallets, before_coin):
        self.wallets = wallets
        self.before_coin = before_coin
        self.item = item
        self.operation_id = operation_id
        self.pipeline_succeeded = None
        self.result = dict(success=False, reward_committed=False)

    def run(self, interactor, override, *, entry, **checkpoints):
        context = interactor.context
        result = context.run_task(entry, override)
        self.pipeline_succeeded = bool(result and result.status.succeeded)
        if not self.pipeline_succeeded and not context.tasker.stopping:
            failure = failed_pipeline_step(context, result, **checkpoints)
            failure.update(interactor.failure_evidence(context))
            if failure.get("visible_coin") is not None and self.before_coin >= 0:
                failure["visible_debit_matches"] = self.before_coin - failure["visible_coin"] == self.item.price
            self.result["pipeline_failure"] = failure
        return self.pipeline_succeeded

    @cached_property
    def wallet_receipt(self):
        return purchase_wallet_evidence(self.operation_id, self.item.price, **self.wallets)


@contextmanager
def capture_purchase(runtime, item, before_coin, *, operation_id, source_type, **evidence):
    transaction = dict(operation_id=operation_id, source_type=source_type, item=snapshot(item),
                       stock_scan_id=runtime.collector.stock_scan_id, **evidence)
    with runtime.session.purchase_wallet_capture(operation_id) as wallets:
        capture = PurchaseCapture(item, operation_id, wallets, before_coin)
        with runtime.session.action_scope(**transaction), runtime.collector.reads.capture("purchase", **transaction):
            runtime.collector.emit("purchase_attempt", phase="before", coins=before_coin,
                wallet_before_observation_id=(wallets["before_wallet"] or {}).get("observation_id"),
                **transaction)
            try:
                yield capture
            finally:
                runtime.collector.emit("purchase_result", phase="after",
                    pipeline_succeeded=capture.pipeline_succeeded,
                    **capture.result, **capture.wallet_receipt, **transaction)


class ShopItemPrice(RuntimeCallback, CustomRecognition):
    def analyze(self, context, argv):
        if context.tasker.stopping:
            return None
        params = json.loads(argv.custom_recognition_param)
        if "before_coin" in params:
            # Modal recognition precedes the shelf visible behind the dialog.
            if classify(context, argv.image, candidates={"shop"}) != "shop":
                return None
        roi = params["roi"]
        screen = ShopInteractor(context)
        screen.image = argv.image
        if "before_coin" in params and screen.get_current_coin() != params["before_coin"]:
            return None
        price, box = screen.read_item_price(roi, standard_price(params["internal_name"], params["quantity"]))
        if price != params["price"]:
            return None
        return CustomRecognition.AnalyzeResult(box=box,
                                               detail={"price": price, "price_roi": roi})
