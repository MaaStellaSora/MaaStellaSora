"""Public observations and per-run state; independent of Maa class registration."""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from .critic.environment import sim
from .critic.presets import DeploymentPreset
from .critic.rules import shared_enhancement_bonus
from .decision_log import DecisionOutput, ForecastState
from .pool_identity import IdentityPools
from .potential_catalogue import PotentialNameIndex
from .potential_holdings import PotentialHoldings, PotentialObservationIncomplete
from .provisional_cards import ProvisionalCardMatcher
from .route_research import RouteResearchEvidence
from .route_state import EVENT_REWARD_BASIS, RouteState, prepare_route


if TYPE_CHECKING:
    from .joint.shelf import PreparedShop
    from .shop_drink_purchase import DrinkPurchase


@dataclass(frozen=True, slots=True)
class EventRoutePreview:
    route: RouteState
    forecast: ForecastState


class ObservationTracker:
    """Route, holdings and pools of one run; a new run builds a new tracker."""

    def __init__(self, preset_data, logger, model, collector=None):
        self.logger = logger
        self.decision_output = DecisionOutput(logger, collector)
        self.route_research = RouteResearchEvidence(collector)
        self.model = model
        self.preset = DeploymentPreset(str(preset_data["name"]), preset_data["pools"])
        self.preset_data = preset_data
        self.name_index = PotentialNameIndex(preset_data)
        self.catalogue = self.name_index.catalogue
        self.provisional_items = self.name_index.provisional_items
        state = sim.PublicState(pools=self.preset.pools, cap=self.preset.total)
        self._route: RouteState = RouteState(state, ((state.node, state.k, state.cBel, Fraction(1)),))
        self.holdings = PotentialHoldings(IdentityPools(self.preset_data))
        self.provisional_matcher = ProvisionalCardMatcher()
        self.portraits = {}
        self.close_potential_page()
        self._event_preview: EventRoutePreview | None = None
        self.logger.debug("[神经网络] 开始新一局，模型=%s，预设=%s，普通目标=%d",
                         self.model.model_id, self.preset.name, self.preset.total)

    @property
    def route(self) -> RouteState:
        return self._route

    @property
    def state(self) -> sim.PublicState:
        return self._route.state

    @property
    def decision_route_ready(self):
        """Whether the current observations identify one route position."""
        return self._route.ready

    @property
    def event_reward_page(self):
        return self._route.event_reward_page

    @property
    def identity_pools(self):
        return self.holdings.pools

    @property
    def pool_order_ready(self):
        return self.identity_pools.ready

    def initialize_bag_inventory(self):
        """Build the fresh run's H and pools from its complete bag observation."""
        self.holdings.load_bag(self.preset_data.get("initial_inventory", ()), self.catalogue,
                               inspected=bool(self.preset_data.get("bag_party")))
        self._update_model(**self.holdings.projection())
        if self.pool_order_ready:
            self.decision_output.expected_total = self.model.initial_expected_total(self.state, self.preset)

    def observe_route(self, phase, coins, *, observed_event=None, commit=True):
        """Resolve the observed route and publish its evidence for live or preview use."""
        before = self._route
        observed = prepare_route(before, phase, coins, observed_event)
        self.route_research.observe(before, observed, phase, coins)
        if commit:
            self._route = observed.route
        recovery_reason = observed.recovery_reason
        if recovery_reason:
            current = observed.route.state
            if recovery_reason == "route_observation_gap":
                self.logger.debug("Route observation: %(before)s -> %(after)s floor=%(floor)s coins=%(coins)s", {
                    "before": before.state.node, "after": current.node, "floor": current.floor, "coins": coins,
                })
            elif coins is not None:
                self.logger.debug("Wallet synchronized to %(coins)s; previous source unresolved", {"coins": coins})
        return observed.route

    def _update_model(self, **fields):
        self._route = replace(self._route, state=replace(self.state, **fields))

    def observe_shop_shelf(self, coins, restocks):
        self._update_model(coins=coins, restocks=restocks, source=None, offer=())

    def accept_shop_menu(self, menu: "PreparedShop"):
        self._route = replace(self._route, state=menu.state)

    def stage_shop_enhancement(self):
        """Advance the fee tier that the accepted menu quoted. A free enhancement keeps it."""
        before = self.state
        paid_index = before.paidIndex if before.freeEnhance else min(len(sim.PRICES) - 1, before.paidIndex + 1)
        source = sim.Source("regular", "any", 0, "SHOP", False)
        self._update_model(freeEnhance=False, paidIndex=paid_index, source=source)
        return before, source

    def restore_shop_enhancement(self, before, staged_source):
        # Restore the checkout fields on a refusal, preserving other observations.
        source = before.source if self.state.source == staged_source else self.state.source
        self._update_model(freeEnhance=before.freeEnhance, paidIndex=before.paidIndex, source=source)

    def leave_shop(self):
        phase = "END" if self.state.node > len(sim.ROUTE) else self.state.shopReturnPhase
        self._update_model(phase=phase, source=None, stock=sim.EMPTY_STOCK, paidIndex=0, firstInitial=False)

    def observe_potential_refresh_wallet(self, coins):
        self._update_model(coins=coins)

    def open_page(self, data, *, drink: "DrinkPurchase | None" = None):
        """Apply one offer the reader has bound and validated, with its drink purchase."""
        source_name = data.params.potential_source
        coins = int(data.current_coin)
        items = data.resolved_items
        page_key = (source_name, bool(data.core_potential), coins, tuple(
            (item["identity"], int(p.old_level), int(p.new_level))
            for item, p in zip(items, data.potentials)))
        if page_key == self._page_key:
            data.offer_bindings.commit(self.portraits, self.provisional_matcher)
            return
        if data.core_potential:
            self.observe_route("CORE", coins)
            self._update_model(phase="ADVANCE")
            self._current_cards, self._page_key = items, page_key
            data.offer_bindings.commit(self.portraits, self.provisional_matcher)
            return
        holdings, retired = self.holdings.observe_offer(data.potentials, items)
        cards = self._offer_cards(data.potentials, items)
        phase, source, source_basis = self._observe_reward_boundary(data.reward_source, coins, data.refresh_count)
        state = self.state
        purchase = drink if source_name in ("drink", "specified_drink") else None
        if purchase is not None:
            state = purchase.reward_state(source_name, state)
        state = replace(self._offer_state(state, phase, source, cards), **holdings.projection())
        self._current_cards, self._page_key = items, page_key
        self.holdings = holdings
        self._route = replace(self._route, state=state, source_basis=source_basis,
                              pending_source=None, pending_event=None)
        data.offer_bindings.commit(self.portraits, self.provisional_matcher)
        for key in retired:
            self.provisional_matcher.display_names.pop(key, None)
        if purchase is not None:
            purchase.commit_reward()

    def _observe_reward_boundary(self, source_name, coins, refresh_count):
        before = self._route
        page_already_open = before.state.phase in ("PAGE", "ENHANCE_PAGE")
        shop_page = source_name in ("drink", "specified_drink", "enhance")
        event_page = source_name == "event"
        if refresh_count == 0 and not shop_page and not event_page and not page_already_open:
            self.observe_route("DRAW", coins)
        else:
            # A real wallet reading still counts if a subsequent drink or enhancement projection fails.
            self._route = replace(before, state=replace(before.state, coins=coins), coins_uncertain=False)
        route = self._route
        if source_name == "enhance":
            return "ENHANCE_PAGE", sim.Source("regular", "any", 0, "SHOP", False), "observed_shop_reward"
        if shop_page:
            role = "main" if source_name == "specified_drink" else "any"
            return "PAGE", sim.Source("regular", role, 0, "SHOP"), "observed_shop_reward"
        source = (route.pending_source if event_page else None) or route.state.source or sim.Source()
        basis = route.source_basis or "reward_source_unconfirmed"
        if event_page and route.pending_event is not None:
            basis = EVENT_REWARD_BASIS
        return "PAGE", source, basis

    @staticmethod
    def _offer_cards(potentials, items):
        cards, indices = [], Counter()
        for potential, item in zip(potentials, items):
            role, quality, target = item["role"], item["quality"], item["target_level"]
            old, new = int(potential.old_level), int(potential.new_level)
            pool_index = 0
            if old == 0:
                pi = 2*(role-1)+quality-1
                offset = indices[pi]
                indices[pi] += 1
                pool_index = offset+1
            cards.append((int(old == 0), role, quality, target, old, new, pool_index))
        return cards

    @staticmethod
    def _offer_state(state, phase, source, cards):
        if source.roleMode == "bound" and cards:
            source = replace(source, boundRole=cards[0][1])
        p, q = state.P, state.Q
        for is_new, _r, _quality, _target, _old, level, _index in cards:
            if is_new:
                if level == 1:
                    p = True
                else:
                    p, q = False, level == 2 and state.h < 10
        if state.h >= 10:
            q = False
        belief = state.eBel
        if phase == "ENHANCE_PAGE":
            bonus = shared_enhancement_bonus((card[4], card[5]) for card in cards)
            belief = sim._enhance_posterior(belief, bonus)
        return replace(state, phase=phase, source=source, offer=tuple(cards), P=p, Q=q, eBel=belief,
                       eventId=0, eventOptions=())

    def choose(self, actions=None, labels=None, *, shop_menu: "PreparedShop | None" = None):
        return self.score_menu(self._route, actions, labels, shop_menu=shop_menu).selected.action

    def score_menu(self, route: RouteState, actions, labels, *, forecast=None,
                   shop_menu: "PreparedShop | None" = None):
        state = shop_menu.state if shop_menu is not None else route.state
        event_related = state.phase == "EVENT" or route.event_reward_page
        if not event_related and not route.ready:
            raise PotentialObservationIncomplete("当前路线位置未确认，无法进行模型决策",
                reason="route_position_unconfirmed")
        routes = None
        if event_related and len(route.candidates) > 1:
            routes = tuple((replace(state, floor=sim.ROUTE[node - 2][1], node=node, k=k, cBel=belief), probability)
                           for node, k, belief, probability in route.candidates)
        decision = self.model.decide(state, actions, self.preset, routes=routes, shop_menu=shop_menu)
        self.decision_output.publish(state, decision, labels, self.identity_pools.snapshot, forecast=forecast)
        return decision

    def close_potential_page(self):
        """End this offer so an identical following reward is a new page."""
        self._current_cards = None
        self._page_key = None

    def selected(self, potential):
        """Book the confirmed take once; its pending operation is the only caller."""
        item = self._current_cards[potential.index]
        if item["rarity_class"] == "core":
            return
        state = sim._select(self.state, potential.index + 1)
        self.holdings.take(item, potential)
        self._route = replace(self._route, state=replace(state, **self.holdings.projection()))

    def preview_event_route(self, coins, *, observed_event):
        """Keep the first menu's route boundary for subsequent OCR revisions."""
        preview = self._event_preview
        if preview is None:
            forecast = self.decision_output.snapshot()
            drawn = self.observe_route("EVENT_DRAW", coins, observed_event=observed_event, commit=False)
            preview = self._event_preview = EventRoutePreview(drawn, forecast)
        route = preview.route
        changed = coins is not None and route.state.coins != coins
        state = replace(route.state, coins=int(coins)) if changed else route.state
        return replace(preview, route=replace(route, state=state, coins_uncertain=coins is None,
                       estimated=route.estimated or coins is None or changed))

    def commit_event_route(self, route: RouteState, forecast: ForecastState):
        """Apply the afterstate of the session's confirmed choice."""
        self._route = route
        self.decision_output.restore(forecast)
        self._event_preview = None
