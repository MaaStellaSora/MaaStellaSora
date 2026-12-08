"""Model economics with neural-only shop observations and confirmed operations."""
import uuid
from .critic.rules import MAX_POTENTIAL_LEVEL, MAX_SHOP_RESTOCKS
from .shop_ui.interactor import ShopInteractor
from .shop_ui.purchase import purchase_override
from .shop_note_purchase import purchase_note

from .tower_sampling_collector import ObservedShopHandler
from .sampling_data import snapshot
from .purchase_evidence import purchase_wallet_evidence
from .pages import BY_NAME, classify
from .ui_flow import read_until
from .value_model import Action, sim, replace


class ShopNavigationFailed(RuntimeError):
    """A model shop action cannot continue on the current page."""

    def __init__(self, action, *, observed_page=None):
        super().__init__(action)
        self.observed_page = observed_page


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

    # The upstream handler calls these internally and ignores False.
    def enter_shopping(self):
        if not super().enter_shopping():
            if self.current_shop_page(required="shopping") == "shopping":
                return True
            raise ShopNavigationFailed("enter_shopping", observed_page=self.last_shop_page)
        return True

    def back_to_main_page(self):
        if not super().back_to_main_page():
            if self.current_shop_page(required="main") == "main":
                return True
            raise ShopNavigationFailed("back_to_main_page", observed_page=self.last_shop_page)
        return True

    def current_shop_page(self, *, required):
        """Confirm a required page in one read window, without further input."""
        def observe(image):
            self.image = image
            page = classify(self.context, image, candidates={"shop", "shop_main"})
            self.last_shop_page = {"shop": "shopping", "shop_main": "main"}.get(page)
            return self.last_shop_page if self.last_shop_page == required else None

        return read_until(self.context, observe, initial_image=self.image)


def run_model_shop(action_handler, context, argv, runtime):
    tracker = runtime.require_tracker()
    data = action_handler._init_data(context, argv.node_name)
    interactor = ModelShopInteractor(context, on_wallet=runtime.observe_wallet)
    handler = ObservedShopHandler(interactor, data, runtime.collector)
    refresh_before = None

    def stop_for_missing(missing, *, reason="shop_observation_incomplete", **observed):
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
        self.unread_note_slots = set()
        self.terminal_departure = False
        if not context.tasker.stopping:
            runtime.stop_model(context, reason, phase="shop", missing=missing,
                observed_coins=data.current_coin if data.current_coin >= 0 else None,
                observed_refresh_remaining=data.refresh_remaining if data.refresh_remaining >= 0 else None,
                observed_enhancement_cost=(data.current_enhancement_cost
                                           if data.current_enhancement_cost >= 0 else None), **observed)
        return False

    def stop_after_failed_action(action, *, navigation=None):
        if context.tasker.stopping:
            return False
        # The failed operation already used its read window. Keep its last
        # observation instead of starting another page or wallet wait.
        page = navigation.observed_page if navigation is not None else interactor.last_shop_page
        if page not in {"shopping", "main"}:
            page = None
        if (action == "RESTOCK" and handler.refresh_attempted is True
                and refresh_before is not None and data.current_coin >= 0
                and refresh_before[0] - data.current_coin == refresh_before[1]):
            tracker.state = replace(tracker.state, restocks=max(0, refresh_before[2] - 1),
                                    coins=data.current_coin)
        missing = [action.lower() + "_confirmation"]
        if action == "RESTOCK":
            missing += data.goods_missing
            if data.current_coin < 0:
                missing.append("current_coin")
            if data.refresh_remaining_observed > 0 and data.refresh_cost <= 0:
                missing.append("refresh_cost")
        return stop_for_missing(missing,
                                reason="shop_action_unconfirmed", observed_shop_page=page)

    if not handler.read_main_page_info():
        return stop_for_missing(["shop_type"])

    def read_goods():
        controls = {"refresh_exhausted": True} if tracker.state.restocks == 0 else {}
        handler.read_goods_page_info(**controls)
        return ((["current_coin"] if data.current_coin < 0 else []) + data.goods_missing
                + (["refresh_remaining"] if not 0 <= data.refresh_remaining <= MAX_SHOP_RESTOCKS else [])
                + (["refresh_cost"] if data.refresh_remaining > 0 and data.refresh_cost <= 0 else []))

    try:
        missing = read_goods()
    except ShopNavigationFailed as error:
        return stop_after_failed_action("OPEN_SHOP", navigation=error)
    shopping_page = True
    if missing or context.tasker.stopping:
        return stop_for_missing(missing)
    try:
        tracker.observe_route("SHOP_UNSEEN", data.current_coin)
    except ValueError as error:
        return stop_for_missing(["route"], reason="shop_route_unresolved", observed_error=str(error))
    while not context.tasker.stopping:
        if not runtime.model_ready(context):
            return stop_for_missing(["model_state"])
        state = tracker.state
        missing = ((["current_coin"] if data.current_coin < 0 else []) + data.goods_missing
                   + (["refresh_remaining"] if not 0 <= data.refresh_remaining <= MAX_SHOP_RESTOCKS else [])
                   + (["refresh_cost"] if data.refresh_remaining > 0 and data.refresh_cost <= 0 else []))
        if missing:
            return stop_for_missing(missing)
        restored, navigated = runtime.note_decisions.prepare_decision_inventory(
            context, interactor.image, "shop", items=shelf.items)
        if navigated:
            interactor.update_image()
        if not restored:
            if context.tasker.stopping or interactor.current_shop_page(required="shopping") != "shopping":
                return self.stop_for_missing(["note_inventory", "shopping_page"])
            # A failed inventory read does not invalidate the confirmed shelf/wallet.
            # The scorer receives the same menu and falls back to ordinary potential.
        if not tracker.decision_route_ready:
            return stop_for_missing(["confirmed_route_position"], reason="shop_model_inputs_unconfirmed")
        if not tracker.identity_pools.available:
            return stop_for_missing(["complete_pool_catalogue"], reason="shop_model_inputs_unconfirmed")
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
        goods, candidates, slots = {}, [], []
        for slot, item in enumerate(data.items, 1):
            slot = getattr(item, "grid_num", slot)
            goods[slot] = item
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
        restocks = data.refresh_remaining
        tracker.state = replace(state, coins=data.current_coin,
                                restocks=restocks,
                                source=None, offer=())
        tracker.observe_shop_shelf(data.current_coin, data.refresh_remaining)
        menu = runtime.prepare_shop_menu(tracker.state, candidates, shelf, enhancement_cost=cost)
        tracker.accept_shop_menu(menu)
        paid_index = tracker.state.paidIndex
        if action.kind == "LEAVE":
            if shopping_page:
                interactor.back_to_main_page()
            # The simulator advances directly to END when no route nodes remain.
            next_phase = "END" if tracker.state.node > len(sim.ROUTE) else tracker.state.shopReturnPhase
            tracker.state = replace(tracker.state, phase=next_phase,
                                    source=None, stock=sim.EMPTY_STOCK,
                                    paidIndex=0, firstInitial=False)
            return True
        if action.kind == "RESTOCK":
            refresh_before = (data.current_coin, data.refresh_cost, tracker.state.restocks)
            try:
                refreshed = handler.refresh()
            except ShopNavigationFailed as error:
                return stop_after_failed_action("RESTOCK", navigation=error)
            if not refreshed or context.tasker.stopping:
                return stop_after_failed_action("RESTOCK")
            tracker.state = replace(tracker.state, restocks=max(0, tracker.state.restocks - 1),
                                    firstInitial=False)
            # refresh() retains the complete shelf from its two matching frames.
            shopping_page = True
            continue
        if action.kind == "ENHANCE":
            # Enhancement keeps the shelf unchanged and updates coin/cost on the main page.
            shopping_page = False
            continue
        if not shopping_page:
            try:
                interactor.enter_shopping()
            except ShopNavigationFailed as error:
                return stop_after_failed_action("OPEN_SHOP", navigation=error)
            shopping_page = True
        source = "specified_drink" if item.trekker_specified else "drink"
        transaction = dict(operation_id=uuid.uuid4().hex, stock_scan_id=runtime.collector.stock_scan_id,
                           item=snapshot(item), source_type=source)
        before_coin = data.current_coin
        purchase = dict(operation_id=transaction["operation_id"], source_type=source,
                        item=item, committed=False)
        tracker.pending_shop_purchase = purchase
        override = {
            **purchase_override(item),
            # Wait for the reward instead of accepting the shelf behind it.
            "星塔_节点_商店_购物_购买道具_确认购买_agent": {
                "next": ["星塔_节点_进入潜能选择_agent"]},
            "星塔_节点_选择潜能_agent": {"attach": {"reserved_coin": 0, "potential_source": source}},
        }
        with runtime.session.purchase_wallet_capture(transaction["operation_id"]) as wallet_evidence:
            runtime.collector.emit("purchase_attempt", phase="before", coins=before_coin,
                wallet_before_observation_id=(wallet_evidence["before_wallet"] or {}).get("observation_id"),
                **transaction)
            with runtime.session.action_scope(**transaction), runtime.collector.capture("purchase", **transaction):
                failure = None
                try:
                    result = context.run_task("星塔_节点_商店_购物_购买道具_agent", override)
                except Exception as error:
                    failure = error
                    result = None
                finally:
                    tracker.pending_shop_purchase = None
                pipeline_succeeded = bool(result and result.status.succeeded) if failure is None else None
                succeeded = pipeline_succeeded and purchase["committed"]
                if succeeded and not context.tasker.stopping:
                    interactor.update_image()
                    shopping_page = purchase.get("return_page") != BY_NAME["shop_main"].node
                    if shopping_page:
                        handler.read_goods_page_info(enter_shopping=False,
                            refresh_exhausted=tracker.state.restocks == 0)
                    else:
                        handler.read_main_page_info(read_coin=True)
            fields = purchase_wallet_evidence(transaction["operation_id"], item.price,
                wallet_evidence["wallets"], before_wallet=wallet_evidence["before_wallet"],
                pipeline_wallet=runtime.session.current_wallet_observation)
            runtime.collector.emit("purchase_result", phase="after", success=succeeded,
                pipeline_succeeded=pipeline_succeeded, reward_committed=purchase["committed"],
                **fields, **transaction)
            if failure is not None:
                raise failure
            if context.tasker.stopping:
                return False
            if not succeeded:
                return stop_for_missing(["purchase_confirmation"], reason="shop_action_unconfirmed")
            if purchase.get("return_page") == BY_NAME["shop_main"].node:
                shopping_page = False
    return False
        action = tracker.choose(shop_menu=menu)

        if action.kind in ("BUY", "BUY_NOTE"):
            self.decision = ShopDecision(action, cost, paid_index, menu.purchase_item(action))
        else:
            self.decision = ShopDecision(action, cost, paid_index)
        self.unread_note_slots.clear()
        if action.kind == "BUY_NOTE":
            purchased = purchase_note(self.context, self.runtime, self.handler, decision.item, action)
            if purchased is None:
                self.unread_note_slots.add(decision.item.grid_num)
                return True
    def terminal_departure_sent(self):
        self.terminal_departure = True
        return True
class ShopTerminalDeparture(CustomRecognition):
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def analyze(self, context, argv):
        if context.tasker.stopping:
            return None
        return [0, 0, 1, 1] if self.runtime.shop_terminal_departure else None
    runtime.shop_terminal_departure = False
        "末店离塔已点击": flow.terminal_departure_sent,
        "末店离塔已确认": flow.confirm_leave,
        "选择购买": ("BUY", "BUY_NOTE"), "选择刷新": ("RESTOCK",),
    runtime.shop_terminal_departure = flow.departed and flow.terminal_departure
