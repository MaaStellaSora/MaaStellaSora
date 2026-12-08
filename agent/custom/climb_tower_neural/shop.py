"""Model economics with neural-only shop observations and confirmed operations."""
from dataclasses import dataclass
from functools import partial

from maa.custom_recognition import CustomRecognition
from .critic.environment import Action, sim
from .critic.rules import MAX_POTENTIAL_LEVEL, MAX_SHOP_RESTOCKS
from .interactor import Interactor
from .shop_ui.interactor import ShopInteractor
from .shop_ui.context import ShelfEntry
from .shop_drink_purchase import purchase_drink
from .shop_note_purchase import purchase_note

from .tower_sampling_collector import ObservedShopHandler
from .purchase_evidence import purchase_wallet_evidence
from .pages import BY_NAME, classify
from .ui_flow import read_until
from .pages import classify
from .ui_flow import read_until, with_frame_context


class ModelShopInteractor(ShopInteractor):
    def __init__(self, context, *, on_wallet=None):
        super().__init__(context, on_wallet=on_wallet)
        self.last_shop_page = None

    def is_shopping(self):
        shopping = classify(self.context, self.image, candidates={"shop"}) == "shop"
        self.last_shop_page = "shopping" if shopping else None
        return shopping

    def is_main_page(self):
        main = classify(self.context, self.image, candidates={"shop_main"}) == "shop_main"
        self.last_shop_page = "main" if main else None
        return main

    def current_shop_page(self, *, required):
        """Confirm a required page in one read window, without further input."""
        def observe(image):
            self.image = image
            page = classify(self.context, image, candidates={"shop", "shop_main"})
            self.last_shop_page = {"shop": "shopping", "shop_main": "main"}.get(page)
            return self.last_shop_page if self.last_shop_page == required else None

        return read_until(self.context, with_frame_context(self, observe), initial_image=self.image)


    handler = ObservedShopHandler(interactor, data, runtime.collector)
SHOP_PREFIX = "星塔_神经网络_商店_"
SHOP_FLOW_NODE = SHOP_PREFIX + "流程"


@dataclass(frozen=True)
class ShopDecision:
    action: Action
    enhancement_cost: int
    paid_index: int
    item: ShelfEntry | None = None


@dataclass(slots=True)
class EnhancementCheckout:
    before: sim.PublicState
    source: sim.Source
    model_wallet: int | None = None
    reward_observed: bool = False
    reward_taken: bool = False

    @classmethod
    def begin(cls, tracker, decision: ShopDecision):
        before, source = tracker.stage_shop_enhancement(decision.enhancement_cost, decision.paid_index)
        return cls(before, source)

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
    def __init__(self, action_handler, context, argv, runtime):
        self.context, self.runtime = context, runtime
        self.tracker = runtime.require_tracker()
        self.data = action_handler._init_data(context, argv.node_name)
        self.interactor = ModelShopInteractor(context, on_wallet=runtime.observe_wallet)
        self.unread_note_slots = set()
        self.decision: ShopDecision | None = None
        self.departed = False
        self.terminal_departure = False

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
        if not runtime.model_ready(context):
            return self.stop_for_missing(["model_state"])
        shelf = runtime.session.shelf_snapshot()
        missing = self.missing_shelf_fields(shelf)
        if missing:
            return self.stop_for_missing(missing)
        interactor.update_image()
        restored, navigated = runtime.note_decisions.prepare_decision_inventory(
            context, interactor.image, "shop", items=shelf.items)
        if navigated:
            interactor.update_image()
        if not restored:
            if context.tasker.stopping or interactor.current_shop_page(required="shopping") != "shopping":
                return self.stop_for_missing(["note_inventory", "shopping_page"])
            # A failed inventory read does not invalidate the confirmed shelf/wallet.
            # The scorer receives the same menu and falls back to ordinary potential.
        return True

    def choose(self):
        runtime, tracker, handler, data = self.runtime, self.tracker, self.handler, self.data
        state = tracker.state
        if not tracker.decision_route_ready:
            return self.stop_for_missing(["confirmed_route_position"], reason="shop_model_inputs_unconfirmed")
        if not tracker.identity_pools.available:
            return self.stop_for_missing(["complete_pool_catalogue"], reason="shop_model_inputs_unconfirmed")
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
            slot = item.grid_num
            if (not item.bought and not item.missing and slot not in self.unread_note_slots
                    and 0 < item.price <= data.current_coin):
                candidates.append(Action("BUY", index=slot, price=item.price, key=f"shop_slot_{slot}"))
        if cost <= data.current_coin and any(row[3] < MAX_POTENTIAL_LEVEL for row in state.H):
            candidates.append(Action("ENHANCE", price=cost))
        if data.refresh_remaining > 0 and 0 < data.refresh_cost <= data.current_coin:
            candidates.append(Action("RESTOCK", price=data.refresh_cost))
        candidates.append(Action("LEAVE"))
        tracker.observe_shop_shelf(data.current_coin, data.refresh_remaining)
        menu = runtime.prepare_shop_menu(tracker.state, candidates, shelf, enhancement_cost=cost)
        tracker.accept_shop_menu(menu)
        paid_index = tracker.state.paidIndex
        transaction = dict(operation_id=uuid.uuid4().hex, stock_scan_id=runtime.collector.stock_scan_id,
                           item=snapshot(item), source_type=source)
        with runtime.session.purchase_wallet_capture(transaction["operation_id"]) as wallet_evidence:
            runtime.collector.emit("purchase_attempt", phase="before", coins=before_coin,
                wallet_before_observation_id=(wallet_evidence["before_wallet"] or {}).get("observation_id"),
                **transaction)
            with runtime.session.action_scope(**transaction), runtime.collector.capture("purchase", **transaction):
            fields = purchase_wallet_evidence(transaction["operation_id"], item.price,
                wallet_evidence["wallets"], before_wallet=wallet_evidence["before_wallet"],
                pipeline_wallet=runtime.session.current_wallet_observation)
            runtime.collector.emit("purchase_result", phase="after", success=succeeded,
                pipeline_succeeded=pipeline_succeeded, reward_committed=purchase["committed"],
                **fields, **transaction)
        action = tracker.choose(shop_menu=menu)

        if action.kind in ("BUY", "BUY_NOTE"):
            self.decision = ShopDecision(action, cost, paid_index, menu.purchase_item(action))
        else:
            self.decision = ShopDecision(action, cost, paid_index)
        return True

    def restock(self):
        self.interactor.update_image()
        tracker = self.tracker
        restocks_before = tracker.state.restocks
        result = self.handler.refresh()
        if self.context.tasker.stopping:
            return False
        tracker.apply_shop_restock(confirmed=result.confirmed, debit_coin=result.debit_coin,
                                   previous_restocks=restocks_before)
        if not result.confirmed:
            return self.stop_after_failed_action("RESTOCK")
        self.unread_note_slots.clear()
        return True

    def enhance(self):
        checkout = EnhancementCheckout.begin(self.tracker, self.decision)
        session = self.runtime.session
        session.pending_enhancement = checkout
        shop_returned = False
        try:
            shop_returned = self.handler._enhance()
        finally:
            session.pending_enhancement = None
            checkout.finish(self.tracker, shop_returned=shop_returned)
        if not shop_returned:
            return self.stop_after_failed_action("ENHANCE")
        return True

    def buy(self):
        decision = self.decision
        action = decision.action
        if action.kind == "BUY_NOTE":
            purchased = purchase_note(self.context, self.runtime, self.handler, decision.item, action)
            if purchased is None:
                self.unread_note_slots.add(decision.item.grid_num)
                return True
        else:
            purchased = purchase_drink(self.context, self.runtime, self.handler, decision.item)
        return purchased or self.stop_for_missing(["purchase_confirmation"], reason="shop_action_unconfirmed")

    def confirm_leave(self):
        self.tracker.leave_shop()
        self.runtime.session.close_shelf()
        self.departed = True
        return True

    def terminal_departure_sent(self):
        self.terminal_departure = True
        return True

    def step(self, step, context):
        parent = self.context
        try:
            return step()
        finally:
            self.context = self.interactor.context = parent

    def chosen(self, kinds, _context, _image):
        return [0, 0, 1, 1] if self.decision.action.kind in kinds else None


class ShopTerminalDeparture(CustomRecognition):
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def analyze(self, context, argv):
        if context.tasker.stopping:
            return None
        return [0, 0, 1, 1] if self.runtime.shop_terminal_departure else None


def run_model_shop(action_handler, context, argv, runtime):
    flow = ShopFlow(action_handler, context, argv, runtime)
    runtime.shop_terminal_departure = False
    actions = {SHOP_PREFIX + name: partial(flow.step, step) for name, step in {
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
    result = Interactor.run_observed_task(context, SHOP_FLOW_NODE, observers, actions=actions)
    if not flow.departed and not context.tasker.stopping:
        flow.stop_after_failed_action(flow.decision.action.kind if flow.decision else "OPEN_SHOP")
    runtime.shop_terminal_departure = flow.departed and flow.terminal_departure
    return bool(result and result.status.succeeded and flow.departed and not context.tasker.stopping)
