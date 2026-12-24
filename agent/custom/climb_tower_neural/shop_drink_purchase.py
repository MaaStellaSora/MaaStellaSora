"""Execute and sample the neural drink purchase transaction."""
from dataclasses import dataclass, replace
import uuid

from .critic.environment import sim
from .pages import POTENTIAL_OFFER_NODE
from .potential_holdings import PotentialObservationIncomplete
from .session import RunSession, ShelfEntry
from .shop_ui.interactor import SHOP_PAGES
from .shop_ui.purchase import DRINK_PURCHASE_NODE, DRINK_RETRY_NODE, capture_purchase, purchase_override


def _consume_drink_stock(state, *, price, trekker_specified):
    """Project one confirmed drink purchase onto the model's stock."""
    drink_type = 2 if trekker_specified else 1
    price_index = sim.DRINK_PRICES.index(price)
    stock = [list(row) for row in state.stock]
    if stock[drink_type - 1][price_index] < 1:
        raise ValueError("已确认饮品奖励没有对应的在售库存")
    stock[drink_type - 1][price_index] -= 1
    return replace(state, stock=tuple(map(tuple, stock)))


@dataclass
class DrinkPurchase:
    session: RunSession
    item: ShelfEntry
    operation_id: str
    source_type: str
    committed: bool = False
    return_page: str | None = None

    def reward_state(self, source_type, state):
        """Project the confirmed reward before acknowledging the shelf change."""
        if self.source_type != source_type:
            raise PotentialObservationIncomplete("饮品奖励来源与本次购买不一致")
        if self.committed:
            return state
        return _consume_drink_stock(state, price=self.item.price, trekker_specified=self.item.trekker_specified)

    def commit_reward(self):
        if not self.committed:
            self.session.mark_shelf_purchased(self.item)
            self.committed = True

    def observe_return(self, confirmed_page: str | None):
        if confirmed_page in SHOP_PAGES:
            self.return_page = confirmed_page


def purchase_drink(context, runtime, handler, item):
    """Return whether the purchase and its potential reward completed."""
    interactor = handler.interactor
    source = "specified_drink" if item.trekker_specified else "drink"
    operation_id = uuid.uuid4().hex
    data = handler.data
    before_coin = data.current_coin
    session = runtime.session
    purchase = DrinkPurchase(session, item, operation_id, source)
    override = {
        **purchase_override(item, DRINK_PURCHASE_NODE),
        **purchase_override(item, DRINK_RETRY_NODE, before_coin=before_coin),
        POTENTIAL_OFFER_NODE: {"attach": {"potential_source": source}},
    }
    with capture_purchase(runtime, item, before_coin, operation_id=operation_id, source_type=source) as capture:
        session.pending_drink_purchase = purchase
        try:
            capture.run(interactor, override, entry=DRINK_PURCHASE_NODE)
        finally:
            session.pending_drink_purchase = None
            succeeded = capture.pipeline_succeeded and purchase.committed
            capture.result.update(success=succeeded, reward_committed=purchase.committed)
        if succeeded and not context.tasker.stopping:
            interactor.update_image()
            if purchase.return_page != "shop_main":
                handler.read_goods_page_info()
            else:
                handler.read_main_page_info(read_coin=True)
    return succeeded and not context.tasker.stopping
