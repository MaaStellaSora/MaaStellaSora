import re
import unicodedata

from custom.climb_tower.climb_tower_shop.interactor import ShopInteractor as NativeShopInteractor

from ..critic.vendor.stella_sim import PRICES
from ..interactor import Interactor
from .price import payable_amount
from utils import logger as logger_module
logger = logger_module.get_logger(__name__)

REFRESH_COST_NODE = "星塔_神经网络_识别刷新花费"
PRICE_NODE = "星塔_神经网络_商店_识别物品价格"
REMAINING_NODE = "星塔_神经网络_商店_识别可刷新次数"
ENHANCEMENT_NODE = "星塔_神经网络_商店_识别强化所需金币"


class ShopInteractor(Interactor):
    check_shop_type = NativeShopInteractor.check_shop_type
    recognize_item_name_quantity = NativeShopInteractor.recognize_item_name_quantity
    is_specified_drink = NativeShopInteractor.is_specified_drink

    def enhance(self, checkout):
        """A core reward ends the nested task before the shop can read or take it."""
        def reached_core(_context):
            checkout.reached_core = True
            return True

        pipeline_override = {
            "星塔_节点_选择潜能_agent": {
                "attach": {
                    "potential_source": "enhance"
                }
            }
        }
        return self.run_observed_task(self.context, "星塔_节点_商店_点击强化_agent", {},
            actions={"星塔_节点_选择潜能_识别核心潜能_agent": reached_core}, overrides=pipeline_override)

    def get_current_coin(self) -> int:
        coin = super().get_current_coin()
        if coin < 0:
            logger.debug("当前商店画面的金币未读完整")
        return coin

    def get_enhancement_cost(self) -> int:
        """强化按钮的金币图标可能打断括号，费用按完整数字或本区服的免费字样读取。"""
        rows = self._recognize(ENHANCEMENT_NODE)
        if not rows or not self._valid_ocr(ENHANCEMENT_NODE, rows):
            return -1
        node = self.context.get_node_data(ENHANCEMENT_NODE)
        free_pattern = node["attach"]["free_pattern"]
        amounts = set()
        for row in rows:
            text = unicodedata.normalize("NFKC", row.text)
            tokens = re.findall(r"[0-9]+", text)
            amounts.update(price for price in PRICES if str(price) in tokens)
            if tokens == ["0"] or re.search(free_pattern, text, re.I):
                amounts.add(0)
        return amounts.pop() if len(amounts) == 1 else -1

    def get_refresh_remaining(self) -> int:
        """识别商店当前剩余刷新次数。"""
        return self._read_number(REMAINING_NODE)

    def get_refresh_cost(self) -> int:
        """识别当前刷新费用。"""
        return self._read_number(REFRESH_COST_NODE)

    def read_item_price(self, roi, standard_price):
        """Return the shelf amount and its text box for purchase confirmation."""
        return payable_amount(self._recognize(PRICE_NODE, roi=roi), roi, standard_price)
