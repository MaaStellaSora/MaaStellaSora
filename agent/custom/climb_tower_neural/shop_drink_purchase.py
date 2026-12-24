"""Execute and sample the neural drink purchase transaction."""
from dataclasses import dataclass
import uuid

from .observation import PotentialObservationIncomplete
from .pages import BY_NAME
from .potential_adapter import consume_drink_stock
from .purchase_evidence import capture_purchase
from .research_compaction import snapshot
from .session import RunSession
from .shop_ui.context import ShelfEntry
from .shop_ui.purchase import DRINK_PURCHASE_NODE, drink_purchase_override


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
        return consume_drink_stock(state, price=self.item.price, trekker_specified=self.item.trekker_specified)

    def commit_reward(self):
        if not self.committed:
            self.session.mark_shelf_purchased(self.item)
            self.committed = True

    def observe_return(self, confirmed_page: str | None):
        if confirmed_page in (BY_NAME["shop"].node, BY_NAME["shop_main"].node):
            self.return_page = confirmed_page


def purchase_drink(context, runtime, handler, item):
    """Return whether the purchase and its potential reward completed."""
    interactor = handler.interactor
    source = "specified_drink" if item.trekker_specified else "drink"
    transaction = dict(operation_id=uuid.uuid4().hex, stock_scan_id=runtime.collector.stock_scan_id,
                       item=snapshot(item), source_type=source)
    data = handler.data
    before_coin = data.current_coin
    session = runtime.session
    purchase = DrinkPurchase(session, item, transaction["operation_id"], source)
    tracker = runtime.require_tracker()
    session.pending_drink_purchase = purchase
    override = {
        **drink_purchase_override(item, before_coin),
        "星塔_节点_选择潜能_agent": {"attach": {"reserved_coin": 0, "potential_source": source}},
    }
    try:
        with capture_purchase(runtime, item, transaction, before_coin) as capture:
            try:
                capture.run(interactor, override, entry=DRINK_PURCHASE_NODE)
            finally:
                session.pending_drink_purchase = None
                succeeded = capture.pipeline_succeeded and purchase.committed
                capture.result.update(success=succeeded, reward_committed=purchase.committed)
            if succeeded and not context.tasker.stopping:
                interactor.update_image()
                shopping_page = purchase.return_page != BY_NAME["shop_main"].node
                if shopping_page:
                    handler.read_goods_page_info(refresh_exhausted=tracker.state.restocks == 0)
                else:
                    handler.read_main_page_info(read_coin=True)
    finally:
        session.pending_drink_purchase = None
    return succeeded and not context.tasker.stopping
