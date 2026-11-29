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

    def enter_shopping(self):
        """进入商店层购物界面。"""
        run_result = self.context.run_task("星塔_节点_商店_商店层_进入购物界面_agent")
        self.image = self.context.tasker.controller.cached_image
        if not (run_result and run_result.status.succeeded):
            logger.error(
                "$agent.custom.action.climb_tower_shop.interactor.enter_shopping.shop_open_failed"
            )
            return False
        logger.debug("进入购物界面成功")
        return True

    def back_to_main_page(self):
        """返回商店层主界面。"""
        run_result = self.context.run_task("星塔_节点_商店_万能返回商店层_agent")
        self.update_image()
        if not (run_result and run_result.status.succeeded):
            logger.error(
                "$agent.custom.action.climb_tower_shop.interactor.back_to_main_page.shop_return_failed"
            )
            return False
        logger.debug("返回商店层主界面成功")
        return True

    def enhance(self) -> bool:
        """强化"""
        pipeline_override = {
            "星塔_节点_选择潜能_agent": {
                "attach": {
                    "potential_source": "enhance"
                }
            }
        }
        run_result = self.context.run_task("星塔_节点_商店_点击强化_agent", pipeline_override)
        self.last_enhance_pipeline_succeeded = bool(run_result.status.succeeded) if run_result is not None else None
        if not self.last_enhance_pipeline_succeeded:
            logger.error(
                "$agent.custom.action.climb_tower_shop.interactor.enhance.enhancement_failed"
            )
            return False
        logger.debug(
            "$agent.custom.action.climb_tower_shop.interactor.enhance.enhancement_succeeded"
        )
        return True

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
