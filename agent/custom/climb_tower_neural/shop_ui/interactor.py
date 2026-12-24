import re
import unicodedata

from custom.climb_tower.climb_tower_shop.interactor import ShopInteractor as NativeShopInteractor

from .. import ui_flow
from ..critic.vendor.stella_sim import PRICES
from ..interactor import Interactor
from ..pages import POTENTIAL_OFFER_NODE, classify
from .price import payable_amount
from utils import logger as logger_module
logger = logger_module.get_logger(__name__)

REFRESH_COST_NODE = "星塔_神经网络_识别刷新花费"
PRICE_NODE = "星塔_神经网络_商店_识别物品价格"
REMAINING_NODE = "星塔_神经网络_商店_识别可刷新次数"
ENHANCEMENT_NODE = "星塔_神经网络_商店_识别强化所需金币"
SHOP_PAGES = {"shop", "shop_main"}


class ShopInteractor(Interactor):
    check_shop_type = NativeShopInteractor.check_shop_type
    recognize_item_name_quantity = NativeShopInteractor.recognize_item_name_quantity
    is_specified_drink = NativeShopInteractor.is_specified_drink
    last_shop_page = None

    def _on_page(self, page, *, candidates):
        seen = classify(self.context, self.image, candidates=candidates)
        self.last_shop_page = {"shop": "shopping", "shop_main": "main"}.get(seen)
        return seen == page

    def is_shopping(self):
        return self._on_page("shop", candidates={"shop"})

    def is_main_page(self):
        return self._on_page("shop_main", candidates={"shop_main"})

    def wait_for_shelf(self):
        """Confirm the shelf in one read window, without further input."""
        def observe(_image):
            return self._on_page("shop", candidates=SHOP_PAGES) or None

        return ui_flow.read_until(self.context, ui_flow.with_frame_context(self, observe),
                                  initial_image=self.image) is not None

    def enhance(self, checkout, quote):
        """A core reward ends the nested task before the shop can read or take it."""
        def reached_core(_context):
            checkout.reached_core = True
            return True

        entry = "星塔_神经网络_商店_强化首点"

        def original_menu(ctx, image):
            if quote.price < 0 or quote.coin < 0 or classify(ctx, image, candidates={"shop_main"}) != "shop_main":
                return None
            # Probes are not receipts. Never publish the old balance as a post-action wallet.
            probe = ShopInteractor(ctx)
            probe.image = image
            if probe.get_enhancement_cost() != quote.price or probe.get_current_coin() != quote.coin:
                return None
            target = ctx.run_recognition(entry, image)
            return target.box if target and target.hit else None

        return ui_flow.run_observed_task(self.context, entry, {
            "星塔_神经网络_商店_强化补点等待": original_menu,
            "星塔_神经网络_商店_强化补点": original_menu,
        }, actions={"星塔_节点_选择潜能_识别核心潜能_agent": reached_core},
            overrides={POTENTIAL_OFFER_NODE: {"attach": {"potential_source": "enhance"}}})

    @classmethod
    def failure_evidence(cls, context, *, enhancement=False):
        """Read the last Pipeline frame without publishing a wallet or confirming an action."""
        probe = cls(context)
        page = classify(context, probe.image, candidates=SHOP_PAGES | {"potential"})
        evidence = dict(last_page=page)
        if enhancement:
            cards = context.run_recognition("星塔_神经网络_商店_强化等待拿走", probe.image)
            evidence["cards_visible"] = bool(cards and cards.hit)
            if page == "shop_main":
                evidence["menu_fee"] = probe.get_enhancement_cost()
        if page in SHOP_PAGES | {"potential"}:
            coin = probe.get_current_coin()
            evidence["visible_coin"] = coin if coin >= 0 else None
        logger.debug("商店操作未确认，末帧识别 %s", evidence)
        return evidence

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
        return self.read_number(REMAINING_NODE)

    def get_refresh_cost(self) -> int:
        """识别当前刷新费用。"""
        return self.read_number(REFRESH_COST_NODE)

    def read_item_price(self, roi, standard_price):
        """Return the shelf amount and its text box for purchase confirmation."""
        return payable_amount(self._recognize(PRICE_NODE, roi=roi), roi, standard_price)
