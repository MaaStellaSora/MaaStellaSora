"""Neural shelf reading, refresh confirmation and enhancement operations."""
from contextlib import nullcontext
from dataclasses import dataclass
import uuid

from custom.climb_tower.climb_tower_shop.handler import ShopHandler as NativeShopHandler

from .context import Item, ShopContext
from .interactor import ShopInteractor
from .price import standard_price
from .. import ui_flow
from ..critic.rules import MAX_SHOP_RESTOCKS
from ..session import ShelfCompleteness
from ..ui_flow import HIT, read_until, with_frame_context
from utils import logger as logger_module

logger = logger_module.get_logger(__name__)


@dataclass(frozen=True)
class ShopQuote:
    coin: int
    price: int

    def paid_balance(self, observed_coin: int) -> int | None:
        if self.coin >= 0 and self.price > 0 and observed_coin >= 0 and self.coin - observed_coin == self.price:
            return observed_coin
        return None


@dataclass(frozen=True)
class ShopRefreshResult:
    """Whether the new shelf was accepted, and the debit seen against the chosen quote."""
    confirmed: bool = False
    debit_coin: int | None = None
    missing: tuple[str, ...] = ()


class RefreshConfirmation:
    """确认货架已刷新，再补齐新货架、余额和下次费用，包括末次控件消失。"""

    def __init__(self, handler: "ShopHandler", quote: ShopQuote):
        self.handler, self.quote = handler, quote
        self.remaining = handler.data.refresh_remaining - 1
        self.coin = -1  # 仅记录点击后实际读到的余额
        self.next_price = -1
        self.refreshed = False  # 已看到新货架，之后只补缺项

    def observe(self):
        """新货架读齐就结束。超时仍有缺项也算已刷新，够不够用由决策前统一检查。"""
        handler = self.handler
        if not (handler.interactor.is_shopping() and self._refreshed()):
            return None
        handler._read_shelf()
        if handler.data.current_coin < 0:
            self._read_coin()
        if self.remaining and self.next_price <= 0:
            self.next_price = handler.interactor.get_refresh_cost()
        return None if self.missing_fields() else HIT

    def _refreshed(self) -> bool:
        """次数减少就是已刷新。点击特效会遮住次数，末次刷新后次数消失，这时改看扣款。"""
        if self.refreshed:
            return True
        handler, data = self.handler, self.handler.data
        self._read_coin()
        paid = self.quote.paid_balance(data.current_coin) is not None
        remaining = -1 if paid and not self.remaining else handler.interactor.get_refresh_remaining()
        data.refresh_remaining_observed = remaining
        self.refreshed = remaining == self.remaining or paid and remaining < 0
        if self.refreshed:
            handler._scan_items = []
        return self.refreshed

    def missing_fields(self):
        """Only report fields actually read after the click, never the previous shelf."""
        missing = list(self.handler.scan_completeness.missing) if self.refreshed else []
        if self.handler.data.current_coin < 0:
            missing.append("current_coin")
        if self.refreshed and self.remaining and self.next_price <= 0:
            missing.append("refresh_cost")
        return tuple(missing)

    def _read_coin(self):
        self.handler.update_coin()
        if self.handler.data.current_coin >= 0:
            self.coin = self.handler.data.current_coin


class ShopHandler:
    _get_item_name_and_quantity = NativeShopHandler._get_item_name_and_quantity
    _parse_item_name = NativeShopHandler._parse_item_name
    update_coin = NativeShopHandler.update_coin
    _update_enhancement_cost = NativeShopHandler._update_enhancement_cost
    _update_shop_type = NativeShopHandler._update_shop_type

    def __init__(self, interactor: ShopInteractor, data: ShopContext, session):
        self.interactor = interactor
        self.data = data
        self.session = session
        self.shop_visit_id = uuid.uuid4().hex
        self._scan_items: list[Item] = []

    @property
    def stock_generation_id(self):
        shelf = self.session.shelf_snapshot()
        return shelf.generation_id if shelf.shop_visit_id == self.shop_visit_id else None

    @property
    def scan_completeness(self):
        return ShelfCompleteness.inspect(self._scan_items)

    def read_main_page_info(self, *, read_coin=False, reward_wallet=None):
        """确认商店主页，优先使用本页余额，缺读时只沿用本次强化已核对的扣后余额。"""
        coin_read = not read_coin
        self.data.current_enhancement_cost = -1
        self.data.estimated_enhancement_cost = None
        if read_coin:
            self.data.current_coin = -1

        def observe(_image):
            nonlocal coin_read
            if not self.interactor.is_main_page():
                return None
            if not self.data.shop_type:
                self._update_shop_type()
            if self.data.current_enhancement_cost < 0:
                self._update_enhancement_cost()
            if not coin_read:
                self.update_coin()
                if self.data.current_coin < 0 and reward_wallet is not None:
                    self.session.use_reward_wallet(reward_wallet)
                    self.data.current_coin = reward_wallet["coin"]
                coin_read = self.data.current_coin >= 0
            return True if self.data.shop_type and coin_read else None

        return read_until(self.interactor.context, with_frame_context(self.interactor, observe),
                          initial_image=self.interactor.image) is not None

    def read_goods_page_info(self, *, refresh_exhausted: bool = False):
        """从已确认的货架补齐缺项。"""
        shelf = self.session.shelf_snapshot()
        purchased = shelf.purchased_slots if shelf.shop_visit_id == self.shop_visit_id else frozenset()
        if refresh_exhausted or self.data.refresh_remaining == 0:
            self.data.refresh_remaining = 0
            self.data.refresh_remaining_observed = -1
            self.data.refresh_remaining_basis = "global_confirmed_refreshes_exhausted"
            self.data.refresh_cost = -1
        coin_read = False
        self.data.current_coin = -1

        def observe(_image):
            nonlocal coin_read
            if not self.interactor.is_shopping():
                return None
            self._update_refresh_info()
            if not coin_read:
                self.update_coin()
                coin_read = self.data.current_coin >= 0
            self._read_shelf(purchased=purchased)
            complete = (coin_read and self.scan_completeness.fields_complete
                        and 0 <= self.data.refresh_remaining <= MAX_SHOP_RESTOCKS
                        and (self.data.refresh_remaining == 0 or self.data.refresh_cost > 0))
            return True if complete else None

        complete = read_until(self.interactor.context, with_frame_context(self.interactor, observe),
                          initial_image=self.interactor.image) is not None
        self._publish_shelf()
        return complete

    def _read_refresh_quote(self) -> ShopQuote | None:
        """点击前在货架上重读余额与费用。"""
        data = self.data
        data.current_coin = data.refresh_cost = -1

        def observe(_image):
            if not self.interactor.is_shopping():
                return None
            if data.current_coin < 0:
                self.update_coin()
            if data.refresh_cost <= 0:
                data.refresh_cost = self.interactor.get_refresh_cost()
            if data.current_coin >= 0 and data.refresh_cost > 0:
                return ShopQuote(data.current_coin, data.refresh_cost)
            return None

        return read_until(self.interactor.context, with_frame_context(self.interactor, observe),
                          initial_image=self.interactor.image)

    def refresh(self, *, frame_scope=lambda new_shelf: nullcontext()) -> ShopRefreshResult:
        """刷新一次，frame_scope 供采样包住每个结果帧。"""
        context, data = self.interactor.context, self.data
        if context.tasker.stopping:
            return ShopRefreshResult()
        listed_quote = ShopQuote(data.current_coin, data.refresh_cost)
        checkout_quote = self._read_refresh_quote()
        if checkout_quote is None:
            missing = []
            if data.current_coin < 0:
                missing.append("current_coin")
            if data.refresh_cost <= 0:
                missing.append("refresh_cost")
            return ShopRefreshResult(missing=tuple(missing))
        data.current_coin = data.refresh_remaining_observed = data.refresh_cost = -1
        result = RefreshConfirmation(self, checkout_quote)

        def observe(_image):
            with frame_scope(not result.refreshed):
                return result.observe()

        prefix = "星塔_神经网络_商店_刷新"
        ui_flow.run_observed_task(context, prefix + "首点", {
            prefix + "结果": with_frame_context(self.interactor, observe),
        })
        stopping = context.tasker.stopping
        confirmed = result.refreshed and not stopping
        if confirmed:
            data.refresh_remaining = result.remaining
            data.refresh_cost = result.next_price if result.remaining else -1
            data.refresh_remaining_basis = ("ocr_after_refresh" if data.refresh_remaining_observed == result.remaining
                                            else "confirmed_refresh_debit_and_new_stock")
            self._publish_shelf(refreshed=True)
            logger.debug("刷新成功")
        elif not stopping:
            logger.debug("商店刷新读数或操作确认仍缺失")
        # The ledger and research anchor the action to the quote on the menu
        # when it was chosen. Shelf acceptance uses the pre-click reread above.
        return ShopRefreshResult(confirmed, listed_quote.paid_balance(result.coin),
                                 () if confirmed else result.missing_fields())

    def _publish_shelf(self, *, refreshed=False):
        self.session.observe_shelf(self._scan_items, shop_visit_id=self.shop_visit_id, refreshed=refreshed)

    def enhance(self, checkout) -> bool:
        """从已确认的商店主页执行一次强化。"""
        quote = ShopQuote(self.data.current_coin, self.data.current_enhancement_cost)
        task = self.interactor.enhance(checkout, quote)
        checkout.pipeline_succeeded = task.status.succeeded if task is not None else None
        if checkout.pipeline_succeeded:
            if checkout.reached_core:
                return False
            wallet = self.session.current_wallet_observation
            verified = (checkout.reward_observed and checkout.reward_taken and wallet and wallet["coin_complete"]
                        and wallet["coin"] == checkout.model_wallet and quote.paid_balance(wallet["coin"]) is not None)
            self.interactor.update_image()
            if self.read_main_page_info(read_coin=True, reward_wallet=wallet if verified else None):
                logger.debug("$agent.custom.action.climb_tower_shop.interactor.enhance.enhancement_succeeded")
                return True
        else:
            logger.error("$agent.custom.action.climb_tower_shop.interactor.enhance.enhancement_failed")
        context = self.interactor.context
        if not context.tasker.stopping:
            checkout.pipeline_failure = dict(ui_flow.failed_pipeline_step(context, task),
                reward_observed=checkout.reward_observed, reward_taken=checkout.reward_taken,
                **self.interactor.failure_evidence(context, enhancement=True))
        return False

    def _read_shelf(self, *, purchased=frozenset()):
        """识别购物界面 8 个格子的道具信息。

        每格保留名称、数量、实价及缺失字段；补读只填缺口。
        同架保留已确认的购买，刷新则重新读取全部格子。
        """
        previous = {item.grid_num: item for item in self._scan_items}
        items = []
        lang = self.data.params.lang

        for i, item_roi in enumerate(self.data.params.item_rois):
            if self.interactor.context.tasker.stopping:
                break
            logger.debug(f"正在识别第 {i + 1} 个格子")
            item = previous.get(i + 1)
            if item is not None and (i + 1 in purchased or not item.missing):
                items.append(item)
                continue
            if item is None:
                item = Item(grid_num=i + 1, price=-1, missing=["name", "quantity", "price"])
            if "name" in item.missing or "quantity" in item.missing:
                name, quantity = self._get_item_name_and_quantity(item_roi)
                if "name" in item.missing:
                    item.internal_name = name
                if "quantity" in item.missing:
                    item.quantity = quantity
                if item.internal_name == "potential_drink":
                    item.trekker_specified = self.interactor.is_specified_drink(item_roi["item_roi"])
            known_name = item.internal_name in self.data.params.item_translations
            if "price" in item.missing and known_name and item.quantity > 0:
                item.price = self._get_item_price(item_roi, item.internal_name, item.quantity)
            item.missing = (["name", "quantity", "price"] if not known_name else
                            (["quantity"] if item.quantity <= 0 else [])
                            + (["price"] if item.price <= 0 else []))
            item.display_name = self.data.params.item_translations.get(item.internal_name, {}).get(lang, ["?"])[0]
            items.append(item)
            if item.missing:
                logger.debug(f"第 {i + 1} 格商品缺读: {item.missing}, "
                             f"name={item.internal_name!r}, quantity={item.quantity}, price={item.price}")

        logger.debug(f"道具列表: {items}")
        self._scan_items = items

    def _get_item_price(self, item_roi: dict[str, list[int]], item_name: str, quantity: int) -> int:
        """通过识别获得商品价格"""
        item_price, _ = self.interactor.read_item_price(item_roi["price_roi"], standard_price(item_name, quantity))
        return item_price

    def _update_refresh_info(self):
        """更新刷新相关信息"""
        if not 0 <= self.data.refresh_remaining <= MAX_SHOP_RESTOCKS:
            self.data.refresh_remaining = self.interactor.get_refresh_remaining()
            self.data.refresh_remaining_observed = self.data.refresh_remaining
            self.data.refresh_remaining_basis = "ocr" if self.data.refresh_remaining >= 0 else "unconfirmed"
        if self.data.refresh_cost <= 0 and self.data.refresh_remaining != 0:
            self.data.refresh_cost = self.interactor.get_refresh_cost()
