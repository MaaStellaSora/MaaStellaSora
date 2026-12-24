"""Model economics with neural-only shop observations and confirmed operations."""
from dataclasses import dataclass
from functools import partial

from . import ui_flow
from .critic.environment import Action, sim
from .critic.rules import MAX_POTENTIAL_LEVEL, MAX_SHOP_RESTOCKS
from .joint.shelf import prepare_shop
from .pages import classify
from .session import ShelfEntry
from .shop_drink_purchase import purchase_drink
from .shop_note_purchase import purchase_note
from .shop_ui.context import ShopContext
from .shop_ui.interactor import SHOP_PAGES, ShopInteractor


SHOP_PREFIX = "星塔_神经网络_商店_"
SHOP_FLOW_NODE = SHOP_PREFIX + "流程"


@dataclass(frozen=True)
class ShopDecision:
    action: Action
    item: ShelfEntry | None = None


@dataclass(slots=True)
class EnhancementCheckout:
    before: sim.PublicState
    source: sim.Source
    model_wallet: int | None = None
    reward_observed: bool = False
    reward_taken: bool = False
    reached_core: bool = False
    pipeline_succeeded: bool | None = None
    pipeline_failure: dict | None = None

    @classmethod
    def begin(cls, tracker):
        return cls(*tracker.stage_shop_enhancement())

    def observe_reward(self, tracker, data):
        before_coin = tracker.state.coins
        try:
            tracker.open_page(data)
        finally:
            # The tracker's wallet update can survive rejection of the card offer.
            if tracker.state.coins != before_coin:
                self.model_wallet = tracker.state.coins
        if tracker.state.phase == "ENHANCE_PAGE":
            self.reward_observed = True

    def finish(self, tracker, *, shop_returned):
        if not (shop_returned or self.model_wallet is not None or self.reward_observed or self.reward_taken):
            tracker.restore_shop_enhancement(self.before, self.source)


class ShopFlow:
    """Keep economic facts while the resource graph dispatches each operation."""
    def __init__(self, context, node_name, runtime, handler_factory):
        self.runtime = runtime
        self.tracker = runtime.require_tracker()
        self.data = ShopContext.from_node(context, node_name)
        self.interactor = ShopInteractor(context, on_wallet=runtime.observe_wallet)
        self.handler = handler_factory(self.interactor, self.data)
        self.unread_note_slots = set()
        self.remaining_actions = ()
        self.decision: ShopDecision | None = None
        self.page_restored = True
        self.departed = False
        self.terminal_departure = False

    @property
    def context(self):
        return self.interactor.context

    def stop_for_missing(self, missing, *, reason="shop_observation_incomplete", **observed):
        context, runtime, data = self.context, self.runtime, self.data
        if not context.tasker.stopping:
            runtime.stop_model(context, reason, phase="shop", missing=missing,
                observed_coins=data.current_coin if data.current_coin >= 0 else None,
                observed_refresh_remaining=data.refresh_remaining if data.refresh_remaining >= 0 else None,
                observed_enhancement_cost=(data.current_enhancement_cost
                                           if data.current_enhancement_cost >= 0 else None), **observed)
        return False

    def stop_after_failed_action(self, action):
        context, data = self.context, self.data
        if context.tasker.stopping:
            return False
        missing = [action.lower() + "_confirmation"]
        if action == "RESTOCK":
            missing += self.handler.scan_completeness.missing
            if data.current_coin < 0:
                missing.append("current_coin")
            if data.refresh_remaining_observed > 0 and data.refresh_cost <= 0:
                missing.append("refresh_cost")
        return self.stop_for_missing(missing,
            reason="shop_action_unconfirmed", observed_shop_page=self.interactor.last_shop_page)

    def navigation_failed(self):
        return self.stop_for_missing(["confirmed_shop_page"], reason="shop_navigation_unconfirmed",
                                     requested_action=self.decision.action.kind)

    def missing_shelf_fields(self, shelf):
        data = self.data
        return ((["current_coin"] if data.current_coin < 0 else []) + list(shelf.completeness.potential_missing)
                + (["readable_shop_slot"] if not shelf.completeness.has_readable_goods else [])
                + (["refresh_remaining"] if not 0 <= data.refresh_remaining <= MAX_SHOP_RESTOCKS else [])
                + (["refresh_cost"] if data.refresh_remaining > 0 and data.refresh_cost <= 0 else []))

    def read_main(self):
        self.interactor.update_image()
        return self.handler.read_main_page_info() or self.stop_for_missing(["shop_type"])

    def initialize_shelf(self):
        self.interactor.update_image()
        self.handler.read_goods_page_info(refresh_exhausted=self.tracker.state.restocks == 0)
        missing = self.missing_shelf_fields(self.runtime.session.shelf_snapshot())
        if missing or self.context.tasker.stopping:
            return self.stop_for_missing(missing)
        try:
            self.tracker.observe_route("SHOP_UNSEEN", self.data.current_coin)
        except ValueError as error:
            return self.stop_for_missing(["route"], reason="shop_route_unresolved", observed_error=str(error))
        return True

    def prepare_decision(self):
        context, runtime, data, interactor = self.context, self.runtime, self.data, self.interactor
        shelf = runtime.session.shelf_snapshot()
        missing = self.missing_shelf_fields(shelf)
        if missing:
            return self.stop_for_missing(missing)
        interactor.update_image()
        self.page_restored, _ = runtime.note_decisions.prepare_decision_inventory(
            context, interactor.image, "shop", items=shelf.items)
        return not context.tasker.stopping

    def decision_ready(self, context, image):
        # Only the Pipeline may resume navigation after an inventory check.
        if self.page_restored or classify(context, image, candidates=SHOP_PAGES | {"bag", "potential"}) in SHOP_PAGES:
            return ui_flow.HIT
        return None

    def choose(self):
        self.page_restored = True
        runtime, tracker, handler, data = self.runtime, self.tracker, self.handler, self.data
        state = tracker.state
        if not tracker.decision_route_ready:
            return self.stop_for_missing(["confirmed_route_position"], reason="shop_model_inputs_unconfirmed")
        cost = data.current_enhancement_cost
        if cost < 0:
            if data.estimated_enhancement_cost is None:
                data.estimated_enhancement_cost = 0 if state.freeEnhance else sim.PRICES[state.paidIndex]
                runtime.collector.emit("runtime_recovery", reason="enhancement_cost_unreadable",
                    recognition_status="estimated", continuation_basis="shop_enhancement_history",
                    estimated_enhancement_cost=data.estimated_enhancement_cost,
                    shop_visit_id=handler.shop_visit_id, stock_scan_id=runtime.collector.stock_scan_id,
                    continued=True)
            cost = data.estimated_enhancement_cost
        shelf = runtime.session.shelf_snapshot()
        candidates = []
        for item in shelf.items:
            if (not item.bought and not item.missing and item.grid_num not in self.unread_note_slots
                    and 0 < item.price <= data.current_coin):
                candidates.append(Action("BUY", index=item.grid_num, price=item.price))
        if cost <= data.current_coin and any(row[3] < MAX_POTENTIAL_LEVEL for row in state.H):
            candidates.append(Action("ENHANCE", price=cost))
        if data.refresh_remaining > 0 and 0 < data.refresh_cost <= data.current_coin:
            candidates.append(Action("RESTOCK", price=data.refresh_cost))
        candidates.append(Action("LEAVE"))
        tracker.observe_shop_shelf(data.current_coin, data.refresh_remaining)
        menu = prepare_shop(tracker.state, candidates, shelf, runtime.notes.purchase_inventory(), enhancement_cost=cost)
        tracker.accept_shop_menu(menu)
        # The Pipeline returns here after each confirmed purchase. Replan if the
        # observed shelf or wallet no longer permits the remaining order.
        if not self.remaining_actions or self.remaining_actions[0] not in menu.actions:
            labels = {}
            for candidate in menu.actions:
                if candidate.kind == "BUY_NOTE":
                    item = menu.purchase_item(candidate)
                    labels[candidate] = f"{item.display_name}×{item.quantity}（{item.price}）"
            selected = tracker.choose(shop_menu=menu, labels=labels)
            self.remaining_actions = (*selected.purchases, selected.action)
        action, self.remaining_actions = self.remaining_actions[0], self.remaining_actions[1:]
        self.decision = ShopDecision(action, menu.purchase_item(action) if action.kind in ("BUY", "BUY_NOTE") else None)
        return True

    def restock(self):
        self.interactor.update_image()
        result = self.handler.refresh()
        if self.context.tasker.stopping:
            return False
        if not result.confirmed:
            return self.stop_after_failed_action("RESTOCK")
        self.unread_note_slots.clear()
        return True

    def enhance(self):
        checkout = EnhancementCheckout.begin(self.tracker)
        session = self.runtime.session
        session.pending_enhancement = checkout
        shop_returned = False
        try:
            shop_returned = self.handler.enhance(checkout)
        finally:
            session.pending_enhancement = None
            checkout.finish(self.tracker, shop_returned=shop_returned)
        if checkout.reached_core and checkout.pipeline_succeeded:
            return self.confirm_leave()
        if not shop_returned:
            return self.stop_after_failed_action("ENHANCE")
        return True

    def buy(self):
        # The Or node can inspect a choice repeatedly. Only the purchase action consumes it.
        with self.runtime.session.lock:
            decision, self.decision = self.decision, None
        if decision is None:
            return False
        action = decision.action
        if action.kind == "BUY_NOTE":
            purchased = purchase_note(self.context, self.runtime, self.handler, decision.item, action)
            if purchased is None:
                self.remaining_actions = ()
                self.unread_note_slots.add(decision.item.grid_num)
                return True
        else:
            purchased = purchase_drink(self.context, self.runtime, self.handler, decision.item)
        return purchased or self.stop_for_missing(["purchase_confirmation"], reason="shop_action_unconfirmed")

    def confirm_leave(self):
        self.tracker.leave_shop()
        self.departed = True
        return True

    def terminal_departure_sent(self):
        self.terminal_departure = True
        return True

    def chosen(self, kinds, _context, _image):
        decision = self.decision
        return ui_flow.HIT if decision and decision.action.kind in kinds else None


def run_model_shop(context, node_name, runtime, handler_factory):
    """Run one shop visit with the handler type chosen by the callback layer."""
    flow = ShopFlow(context, node_name, runtime, handler_factory)
    runtime.session.shop_terminal_departure = False
    actions = {SHOP_PREFIX + name: ui_flow.with_frame_context(flow.interactor, step) for name, step in {
        "流程": flow.read_main,
        "初始货架": flow.initialize_shelf,
        "决策准备": flow.prepare_decision,
        "决策": flow.choose,
        "选择购买": flow.buy,
        "选择刷新": flow.restock,
        "选择强化": flow.enhance,
        "页面切换失败": flow.navigation_failed,
        "末店离塔已点击": flow.terminal_departure_sent,
        "普通离店已确认": flow.confirm_leave,
        "末店离塔已确认": flow.confirm_leave,
    }.items()}
    observers = {SHOP_PREFIX + name: partial(flow.chosen, kinds) for name, kinds in {
        "选择购买": ("BUY", "BUY_NOTE"), "选择刷新": ("RESTOCK",),
        "选择强化": ("ENHANCE",), "选择离店": ("LEAVE",),
    }.items()}
    observers[SHOP_PREFIX + "决策"] = flow.decision_ready
    observers[SHOP_PREFIX + "核心潜能离店已确认"] = lambda *_: ui_flow.HIT if flow.departed else None
    result = ui_flow.run_observed_task(context, SHOP_FLOW_NODE, observers, actions=actions)
    if not flow.departed and not context.tasker.stopping:
        if not flow.page_restored:
            flow.stop_for_missing(["confirmed_shop_page"], reason="shop_navigation_unconfirmed")
        else:
            flow.stop_after_failed_action(flow.decision.action.kind if flow.decision else "OPEN_SHOP")
    runtime.session.shop_terminal_departure = flow.departed and flow.terminal_departure
    return bool(result and result.status.succeeded and flow.departed and not context.tasker.stopping)
