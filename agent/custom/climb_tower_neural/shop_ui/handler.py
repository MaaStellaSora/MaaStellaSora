"""Neural shelf reading, refresh confirmation and enhancement operations."""
from dataclasses import dataclass
import uuid

from custom.climb_tower.climb_tower_shop.handler import ShopHandler as NativeShopHandler

from .context import Item, ShelfCompleteness, ShopContext
from .interactor import ShopInteractor
from .price import price_key
from ..critic.rules import MAX_SHOP_RESTOCKS
from ..interactor import failed_pipeline_step
from ..session import ShelfView
from ..ui_flow import read_until, with_frame_context
from utils import logger as logger_module

logger = logger_module.get_logger(__name__)


@dataclass(frozen=True)
class ConfirmedShelfRefresh:
    shelf: ShelfView | None
    remaining: int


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
    """Accepted shelf and its observed debit, independent of task status."""
    accepted: ConfirmedShelfRefresh | None = None
    debit_coin: int | None = None

    @property
    def confirmed(self) -> bool:
        return self.accepted is not None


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
        return self.session.shelf_generation_for(self.shop_visit_id)

    @property
    def scan_completeness(self):
        return ShelfCompleteness.inspect(self._scan_items, self.data.params)

    def read_main_page_info(self, *, read_coin=False, reward_wallet=None):
        """确认商店主页，优先使用本页余额，缺读时只沿用本次强化已核对的扣后余额。"""
        coin_read = not read_coin
        self.data.current_enhancement_cost = -1
        self.data.estimated_enhancement_cost = None
        if read_coin:
            self.data.current_coin = -1

        def observe(image):
            nonlocal coin_read
            self.interactor.image = image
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
        purchased = self.session.purchased_slots(self.shop_visit_id)
        if refresh_exhausted:
            self.data.refresh_remaining = 0
            self.data.refresh_remaining_observed = -1
            self.data.refresh_remaining_basis = "global_confirmed_refreshes_exhausted"
            self.data.refresh_cost = -1
        coin_read = False
        self.data.current_coin = -1

        def observe(image):
            nonlocal coin_read
            self.interactor.image = image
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

    def _confirm_refresh(self, *, frame_capture=None) -> ShopRefreshResult:
        """以次数减少或实付费用与完整货架确认刷新，包括末次控件消失。"""
        if self.interactor.context.tasker.stopping:
            return ShopRefreshResult()
        listed_quote = ShopQuote(self.data.current_coin, self.data.refresh_cost)
        current_refresh_remaining = self.data.refresh_remaining
        coin_read, cost_read = False, False

        def before_refresh(image):
            nonlocal coin_read, cost_read
            self.interactor.image = image
            if not self.interactor.is_shopping():
                return None
            if not coin_read:
                self.update_coin()
                coin_read = self.data.current_coin >= 0
            if not cost_read:
                self.data.refresh_cost = self.interactor.get_refresh_cost()
                cost_read = self.data.refresh_cost > 0
            if coin_read and cost_read:
                return ShopQuote(self.data.current_coin, self.data.refresh_cost)
            return None

        checkout_quote = read_until(self.interactor.context, with_frame_context(self.interactor, before_refresh),
                                    initial_image=self.interactor.image)
        if checkout_quote is None:
            return ShopRefreshResult()

        previous = None
        new_scan = True
        stable = False
        basis = None
        partial = None
        result_coin = None
        self.data.refresh_cost = -1

        def read_result_wallet():
            nonlocal result_coin
            self.update_coin()
            result_coin = self.data.current_coin

        def observed(image):
            nonlocal previous, new_scan, stable, basis, partial
            self.interactor.image = image
            if not self.interactor.is_shopping():
                partial = None
                return None
            if stable:
                if self.data.current_coin < 0:
                    read_result_wallet()
                if self.data.refresh_cost <= 0 and current_refresh_remaining > 1:
                    self.data.refresh_cost = self.interactor.get_refresh_cost()
                if self.data.current_coin >= 0 and (current_refresh_remaining == 1 or self.data.refresh_cost > 0):
                    return basis, current_refresh_remaining - 1
                return None
            read_result_wallet()
            debit_confirmed = checkout_quote.paid_balance(self.data.current_coin) is not None
            # The final global refresh removes these controls. A paid,
            # complete shelf can contain the same goods as the previous one.
            remaining = (-1 if debit_confirmed and current_refresh_remaining == 1
                         else self.interactor.get_refresh_remaining())
            self.data.refresh_remaining_observed = remaining
            count_confirmed = remaining >= 0 and remaining == current_refresh_remaining - 1
            if not (count_confirmed or debit_confirmed and remaining < 0):
                previous, new_scan = None, True
                partial = None
                return None
            if new_scan:
                self._scan_items = []
                new_scan = False
            self._read_shelf()
            completeness = self.scan_completeness
            complete = (len(self._scan_items) == len(self.data.params.item_rois)
                        and {item.grid_num for item in self._scan_items}
                        == set(range(1, len(self.data.params.item_rois) + 1))
                        and not completeness.potential_missing and completeness.has_readable_goods)
            if not complete:
                partial = None
                return None
            stock = tuple(sorted((item.grid_num, item.internal_name, item.quantity,
                                  item.price, item.trekker_specified) for item in self._scan_items))
            basis = ("ocr_after_refresh" if count_confirmed else
                     "confirmed_refresh_debit_and_new_stock")
            result = basis, current_refresh_remaining - 1, stock
            consistent = result == previous
            stable = consistent and completeness.fields_complete
            previous, new_scan = result, True
            partial = None
            if not consistent:
                return None
            if current_refresh_remaining > 1:
                self.data.refresh_cost = self.interactor.get_refresh_cost()
            ready = (self.data.current_coin >= 0
                     and (current_refresh_remaining == 1 or self.data.refresh_cost > 0))
            if ready and not stable:
                partial = basis, current_refresh_remaining - 1
            return (basis, current_refresh_remaining - 1) if ready and stable else None

        def observe_frame(image):
            return (observed(image) if frame_capture is None else
                    frame_capture(observed, image, new_scan=new_scan and not stable))

        confirmed = None

        def confirm_frame(image):
            nonlocal confirmed
            confirmed = observe_frame(image)
            return [0, 0, 1, 1] if confirmed is not None else None

        prefix = "星塔_神经网络_商店_刷新"
        ShopInteractor.run_observed_task(self.interactor.context, prefix + "首点", {
            prefix + "结果": with_frame_context(self.interactor, confirm_frame),
        })
        if confirmed is None and not self.interactor.context.tasker.stopping:
            confirmed = partial
        # The ledger and research anchor the action to the quote on the menu
        # when it was chosen. Shelf acceptance uses the pre-click reread above.
        debit_coin = listed_quote.paid_balance(result_coin) if result_coin is not None else None
        if confirmed is not None:
            basis, remaining = confirmed
            self.data.refresh_remaining_basis, self.data.refresh_remaining = basis, remaining
            shelf = None
            if not self.interactor.context.tasker.stopping:
                self._publish_shelf(refreshed=True)
                shelf = self.session.shelf_snapshot()
            logger.debug("刷新成功")
            return ShopRefreshResult(ConfirmedShelfRefresh(shelf, remaining), debit_coin)
        if not self.interactor.context.tasker.stopping:
            logger.debug("商店刷新读数或操作确认仍缺失")
        return ShopRefreshResult(debit_coin=debit_coin)

    def _publish_shelf(self, *, refreshed=False):
        self.session.observe_shelf(self._scan_items, shop_visit_id=self.shop_visit_id,
                                   params=self.data.params, refreshed=refreshed)

    def _enhance(self, checkout) -> bool:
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
            checkout.pipeline_failure = dict(failed_pipeline_step(context, task),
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
        roi = item_roi["price_roi"]
        standard_price = self.data.params.item_standard_prices.get(price_key(item_name, quantity))
        item_price, _ = self.interactor.read_item_price(roi, standard_price)
        return item_price

    def _update_refresh_info(self):
        """更新刷新相关信息"""
        if not 0 <= self.data.refresh_remaining <= MAX_SHOP_RESTOCKS:
            self.data.refresh_remaining = self.interactor.get_refresh_remaining()
            self.data.refresh_remaining_observed = self.data.refresh_remaining
            self.data.refresh_remaining_basis = "ocr" if self.data.refresh_remaining >= 0 else "unconfirmed"
        if self.data.refresh_cost <= 0 and self.data.refresh_remaining != 0:
            self.data.refresh_cost = self.interactor.get_refresh_cost()
