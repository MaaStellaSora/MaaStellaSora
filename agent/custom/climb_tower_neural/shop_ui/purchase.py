"""Locate a shelf price on the current frame before the purchase pipeline clicks."""
import json
from copy import deepcopy

from maa.custom_recognition import CustomRecognition

SHOP_PRICE_RECOGNITION = "stella_value_shop_item_price"
DRINK_RETRY_WAIT_NODE = "星塔_神经网络_商店_特饮货架补点等待"
DRINK_RETRY_NODE = "星塔_神经网络_商店_特饮货架补点"
PURCHASE_CONFIRM_NODE = "星塔_节点_商店_购物_购买道具_确认购买_agent"
DRINK_PURCHASE_NODE = "星塔_神经网络_商店_购买特饮"
NOTE_PURCHASE_NODE = "星塔_神经网络_商店_购买音符"


def purchase_override(item, node="星塔_节点_商店_购物_购买道具_agent"):
    return {node: {
        "recognition": {"type": "Custom", "param": {
            "custom_recognition": SHOP_PRICE_RECOGNITION,
            "custom_recognition_param": {"roi": item.price_roi, "price": item.price,
                                         "internal_name": item.internal_name, "quantity": item.quantity},
        }},
        "action": {"type": "Click", "param": {"target": True}},
    }}


def drink_purchase_override(item, before_coin):
    override = purchase_override(item, DRINK_PURCHASE_NODE)
    first = override[DRINK_PURCHASE_NODE]
    retry_recognition = deepcopy(first["recognition"])
    retry_recognition["param"]["custom_recognition_param"]["before_coin"] = before_coin
    override[DRINK_RETRY_NODE] = {"recognition": retry_recognition}
    return override


class ShopItemPrice(CustomRecognition):
    def analyze(self, context, argv):
        from .interactor import ShopInteractor
        from .price import price_key

        if context.tasker.stopping:
            return None
        params = json.loads(argv.custom_recognition_param)
        if "before_coin" in params:
            from ..pages import classify

            # Modal recognition precedes the shelf visible behind the dialog.
            if classify(context, argv.image, candidates={"shop"}) != "shop":
                return None
        roi = params["roi"]
        screen = ShopInteractor(context)
        screen.image = argv.image
        if "before_coin" in params and screen.get_current_coin() != params["before_coin"]:
            return None
        from .context import ITEM_STANDARD_PRICES
        price, box = screen.read_item_price(roi,
            ITEM_STANDARD_PRICES.get(price_key(params["internal_name"], params["quantity"])))
        if price != params["price"]:
            return None
        return CustomRecognition.AnalyzeResult(box=box,
                                               detail={"price": price, "price_roi": roi})
