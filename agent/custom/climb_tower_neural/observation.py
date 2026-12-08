"""Public observations and per-run state; independent of Maa class registration."""
from datetime import datetime
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING

from .critic.environment import sim
from .critic.rules import MAX_POTENTIAL_LEVEL, shared_enhancement_bonus
from .decision_log import DecisionOutput, ForecastState
from .name_matching import clean_name as _clean
from .pool_identity import IdentityPools
from .potential_catalogue import PotentialNameIndex
from .potential_holdings import PotentialHoldings, PotentialObservationIncomplete
from .provisional_cards import ProvisionalCardMatcher
from .route_state import RouteState, has_combined_wallet_path, prepare_route
from .session import RunSession


if TYPE_CHECKING:
    from .joint.adapter import PreparedShop
    from .shop_drink_purchase import DrinkPurchase


def require_potential_identity(name, items):
    if len(items) == 1:
        return items[0]
    raise PotentialObservationIncomplete(f"本帧潜能名称归属未确认：{name!r}，等待下一帧识别")


@dataclass(frozen=True, slots=True)
class EventRoutePreview:
    route: RouteState
    forecast: ForecastState


def potential_levels_valid(old, new, source):
    if old == 0:
        return source != "enhance" and 1 <= new <= 3
    if source == "enhance":
        return 1 <= old < MAX_POTENTIAL_LEVEL and new in (old + 1, min(MAX_POTENTIAL_LEVEL, old + 2))
    return 1 <= old < MAX_POTENTIAL_LEVEL and new == old + 1


class ObservationTracker:
    def __init__(self, preset_data, logger, model, collector=None, *, session=None):
        self.logger = logger
        self.collector = collector
        self.decision_output = DecisionOutput(logger, collector)
        self.session = session if session is not None else RunSession()
        self.model = model
        self.preset = self.model.preset(preset_data)
        self.preset_data = preset_data
        self.name_index = PotentialNameIndex(preset_data)
        self.catalogue = self.name_index.catalogue
        self.provisional_items = self.name_index.provisional_items
        self.reset()

    def reset(self):
        self.run_id = (getattr(self.collector, "run", None) or {}).get("run_id")
        self.decision_index = 0
        self.decision_output.reset()
        state = self.model.initial(self.preset)
        self._route: RouteState = RouteState(state, ((state.node, state.k, state.cBel, Fraction(1)),))
        self.holdings = PotentialHoldings(IdentityPools(self.preset_data))
        self.provisional_matcher = ProvisionalCardMatcher()
        self.trekkers = {}
        self.close_potential_page()
        self.session.cache_event_decision(None)
        self._event_preview: EventRoutePreview | None = None
        if self.pool_order_ready:
            self.decision_output.expected_total = self.model.initial_expected_total(self.state, self.preset)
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

    def identify(self, name, *, role=None, rarity=None):
        return require_potential_identity(name, self.name_index.known_candidates(name, role=role, rarity=rarity))

    def initialize_bag_inventory(self):
        """Build the fresh run's H and pools from its complete bag observation."""
        def lookup(identity, row):
            return self.catalogue.get(identity) or self.identify(
                row.get("name", ""), role=row["role"], rarity=row["rarity_class"])

        self.holdings.load_bag(self.preset_data.get("initial_inventory", ()), lookup,
                               inspected=bool(self.preset_data.get("bag_party")))
        self._update_model(**self.holdings.projection())
        self.decision_output.expected_total = None
        if self.pool_order_ready:
        interval_record = (self._record_event_wallet_interval(coins, candidates)
                           if not recovery_reason and self.pending_event is not None else None)
        if self.source_observation is not None and interval_record is not None:
            self.source_observation["wallet_interval_record_id"] = interval_record
            self.decision_output.expected_total = self.model.initial_expected_total(self.state, self.preset)

    def observe_route(self, phase, coins, *, observed_event=None, commit=True):
        """Resolve the observed route and publish its evidence for live or preview use."""
        before = self._route
        observed = prepare_route(before, phase, coins, observed_event)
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
            if self.collector and self.collector.enabled:
                self.collector.emit("runtime_recovery", reason=recovery_reason,
                    observed_phase=phase, observed_coins=int(coins) if coins is not None else None,
                    wallet_observation_complete=coins is not None,
                    previous_node=current.node, previous_floor=current.floor, previous_coins=current.coins,
                    recovered_node=node, recovered_floor=floor, route_basis="model_route_inference",
                    skipped_observation_count=skipped, continued=True,
                    observed_floor_record_id=(floor_anchor.get("floor_observation_id")
                        or floor_anchor.get("record_id")) if floor_anchor else None)

    def _record_event_wallet_interval(self, coins, candidates):
        """Record the observed total; component amounts remain rule inferences."""
        if not self.collector or not self.collector.enabled:
            return None
        event = self.collector.event or {}
        before = event.get("wallet_before") or {}
        after = self.collector.last_wallet or {}
        if not (event.get("clicked") and before.get("coin_complete") and after.get("coin_complete")
                and before.get("coin") == self.state.coins and after.get("coin") == coins):
            return None
        paths = set()
        for node, k, belief, _route_probability in self.route_candidates:
            for g, f, _prior in belief:
                for _probability, desc, _latent in sim._coin_paths(node, k, g, f):
                    if desc not in candidates:
                        continue
                    battles = tuple((floor, base) for kind, floor, base in sim.ROUTE[node-1:desc[0]-1]
                                    if kind == "BATTLE")
                    for delta, _event_probability in self._event_coin_deltas():
                        if battles and self.state.coins + delta + desc[4] == coins:
                            base = sum(amount for _floor, amount in battles)
                            paths.add((delta, battles, base, desc[4] - base))
        if not paths:
            return None
        return self.collector.emit("wallet_interval_observed", source_type="combined_interval",
            interval_basis="event_then_battle_without_intermediate_wallet_capture",
            complete=True, independently_observed=False, analysis_eligible=False, probability_eligible=False,
            analysis_exclusion_reason="combined_sources_not_separable",
            coins_before=self.state.coins, coins_after=coins, delta=coins-self.state.coins,
            before_wallet_observation_id=before.get("record_id"),
            after_wallet_observation_id=after.get("record_id"),
            event_choice_record_id=event.get("choice_record_id"),
            event_click_record_id=event.get("click_record_id"),
            event_id=event.get("event_id"))
        return observed.route

    def _update_model(self, **fields):
        self._route = replace(self._route, state=replace(self.state, **fields))

    def observe_shop_shelf(self, coins, restocks):
        self._update_model(coins=coins, restocks=restocks, source=None, offer=())

    def accept_shop_menu(self, menu: "PreparedShop"):
        self._route = replace(self._route, state=menu.state)

    def stage_shop_enhancement(self, cost, paid_index):
        before = self.state
        paid_index = paid_index if cost == 0 else min(len(sim.PRICES) - 1, paid_index + 1)
        source = sim.Source("regular", "any", 0, "SHOP", False)
        self._update_model(freeEnhance=False, paidIndex=paid_index, source=source)
        return before, source

    def restore_shop_enhancement(self, before, staged_source):
        # Restore the checkout fields on a refusal, preserving other observations.
        source = before.source if self.state.source == staged_source else self.state.source
        self._update_model(freeEnhance=before.freeEnhance, paidIndex=before.paidIndex, source=source)

    def apply_shop_restock(self, *, confirmed, debit_coin, previous_restocks):
        if confirmed:
            self._update_model(restocks=max(0, self.state.restocks - 1), firstInitial=False)
        elif debit_coin is not None:
            self._update_model(restocks=max(0, previous_restocks - 1), coins=debit_coin)

    def leave_shop(self):
        phase = "END" if self.state.node > len(sim.ROUTE) else self.state.shopReturnPhase
        self._update_model(phase=phase, source=None, stock=sim.EMPTY_STOCK, paidIndex=0, firstInitial=False)

    def observe_potential_refresh_wallet(self, coins):
        self._update_model(coins=coins)

    def open_page(self, data, *, drink: "DrinkPurchase | None" = None):
        """Apply one valid card frame, including the associated drink purchase."""
        source_name = data.params.potential_source
        coins = int(data.current_coin)
        if coins < 0:
            raise PotentialObservationIncomplete("神经网络未读到当前金币")
        items = self._identify_offer(data, source_name)
        page_key = (source_name, bool(data.core_potential), coins, tuple(
            (item["identity"], int(p.old_level), int(p.new_level))
            for item, p in zip(items, data.potentials)))
        if page_key == self._page_key:
            self._remember_offer(data)
            return
        if data.core_potential:
            self.session.cache_event_decision(None)
            self.observe_route("CORE", coins)
            self._update_model(phase="ADVANCE")
            self._current_cards = items
            self._page_key, self.selected_page_index = page_key, None
            self._remember_offer(data)
            return
        holdings, retired = self.holdings.observe_offer(data.potentials, items)
        cards = self._offer_cards(data.potentials, items)
        phase, source, source_observation = self._observe_reward_boundary(
            source_name, coins, data.level_upped, data.refresh_count)
        state = self.state
        purchase = drink if source_name in ("drink", "specified_drink") else None
        if purchase is not None:
            state = purchase.reward_state(source_name, state)
            source_observation = dict(source_observation, purchase_operation_id=purchase.operation_id)
        state = replace(self._offer_state(state, phase, source, cards), **holdings.projection())
        self._current_cards = items
        self.holdings = holdings
        self._route = replace(self._route, state=state, pending_source=None,
                              source_observation=MappingProxyType(dict(source_observation)),
                              pending_source_observation=None, pending_event=None)
        self._page_key, self.selected_page_index = page_key, None
        self._remember_offer(data)
        for key in retired:
            self.provisional_matcher.display_names.pop(key, None)
        if purchase is not None:
            purchase.commit_reward()

    def _remember_offer(self, data):
        bindings = getattr(data, "offer_bindings", None)
        if bindings is not None:
            bindings.commit(self.trekkers, self.provisional_matcher)

    def _identify_offer(self, data, source_name):
        normalized = []
        observed_items = getattr(data, "resolved_items", ())
        for index, potential in enumerate(data.potentials):
            if not _clean(potential.name):
                raise PotentialObservationIncomplete("本帧潜能名称为空")
            old, new = int(potential.old_level), int(potential.new_level)
            if not data.core_potential:
                if not potential_levels_valid(old, new, source_name):
                    raise PotentialObservationIncomplete(
                        f"潜能等级与来源规则不一致：{potential.name} {old}→{new}")
            normalized.append(observed_items[index] if observed_items else self.identify(
                potential.name, role=potential.trekker.index + 1, rarity=potential.rarity))
        identities = [(item["role"], item["identity"]) for item in normalized]
        if len(set(identities)) != len(identities):
            raise PotentialObservationIncomplete("同页候选包含重复潜能身份")
        if (not data.core_potential and source_name != "enhance"
                and len({item["role"] for item in normalized}) > 1):
            raise PotentialObservationIncomplete("普通潜能页出现多个角色的候选")
        return normalized

    def _observe_reward_boundary(self, source_name, coins, level_upped, refresh_count):
        before = self._route
        page_already_open = before.state.phase in ("PAGE", "ENHANCE_PAGE")
        self.session.cache_event_decision(None)
        shop_page = source_name in ("drink", "specified_drink", "enhance")
        event_page = before.state.phase == "EVENT" or before.pending_source is not None
        use_pending_source = True
        if level_upped and not shop_page:
            event_page = False
            use_pending_source = False
        elif event_page and before.pending_event is not None:
            eid, oid = before.pending_event
            outcomes = [row for row in sim.EVENT_DATA[eid][2][oid][1] if row[0]]
            # A guaranteed card reward is still an event reward when the
            # preceding wallet OCR was wrong. Do not consume a natural draw.
            event_page = (all(kind != "none" for _n, _d, _delta, kind, _scope in outcomes)
                          or any(kind != "none" and before.state.coins + delta == coins
                                 for _n, _d, delta, kind, _scope in outcomes))
            use_pending_source = event_page
        if refresh_count == 0 and not shop_page and not event_page and not page_already_open:
            self.observe_route("DRAW", coins)
        else:
            # A real wallet reading still counts if a subsequent drink or enhancement projection fails.
            self._route = replace(before, state=replace(before.state, coins=coins), coins_uncertain=False)
        route = self._route
        if source_name == "enhance":
            source = sim.Source("regular", "any", 0, "SHOP", False)
            source_observation = dict(status="confirmed", complete=True, basis="observed_shop_reward")
            phase = "ENHANCE_PAGE"
        elif shop_page:
            source = sim.Source("regular", "main" if source_name == "specified_drink" else "any", 0, "SHOP")
            source_observation = dict(status="confirmed", complete=True, basis="observed_shop_reward")
            phase = "PAGE"
        else:
            source = (route.pending_source if use_pending_source else None) or route.state.source or sim.Source()
            pending_observation = route.pending_source_observation if use_pending_source else None
            source_observation = pending_observation or route.source_observation
            if event_page and route.pending_event is not None:
                source_observation = dict(status="confirmed", complete=True,
                    basis="recognized_event_option_and_reward_page",
                    event_id=route.pending_event[0], option_id=route.pending_event[1])
            if source_observation is None:
                source_observation = dict(status="estimated", complete=False, basis="reward_source_unconfirmed")
            phase = "PAGE"
        return phase, source, source_observation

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

    def choose(self, actions=None, labels=None, *, decision_context=None, shop_menu: "PreparedShop | None" = None):
        decision = self.score_menu(self._route, actions, labels, decision_context=decision_context, shop_menu=shop_menu)
        return decision.selected.action

    def score_menu(self, route: RouteState, actions, labels, *, decision_context, forecast=None,
                   shop_menu: "PreparedShop | None" = None):
        state = shop_menu.state if shop_menu is not None else route.state
        event = state.phase == "EVENT" and (decision_context or {}).get("kind") == "event"
        event_related = event or route.event_reward_page
        if not event_related and not route.ready:
            raise PotentialObservationIncomplete("当前路线位置未确认，无法进行模型决策",
                reason="route_position_unconfirmed")
        if not self.identity_pools.available:
            raise PotentialObservationIncomplete("完整潜能身份目录未确认", reason="pool_catalogue_incomplete")
        actions = tuple(actions) if actions is not None else None
        inputs = {"decision_context": decision_context} if decision_context is not None else {}
        if shop_menu is not None:
            inputs["shop_menu"] = shop_menu
        if event_related and len(route.candidates) > 1:
            inputs["routes"] = tuple((replace(state, floor=sim.ROUTE[node - 2][1], node=node, k=k,
                cBel=belief), probability) for node, k, belief, probability in route.candidates)
        decision = self.model.decide(state, actions, self.preset, **inputs)
        record = dict(decision, time=datetime.now().astimezone().isoformat(), preset=self.preset.name,
                      phase=self.state.phase, floor=self.state.floor, node=self.state.node,
                      coins=self.state.coins, wallet_route_sync_estimated=self.route_estimated)
        if event_related:
            record.update(self.event_location())
            if not record["floor_confirmed"]:
                record["node"] = None
                record["public_state_basis"] = "representative_route_for_event_evaluation"
        self.decision_index += 1
        record.update(
            log_schema_version="maa_public_decision_v3", run_id=self.run_id,
            previous_expected_total=previous_total, expected_total=selected_total,
            option_forecasts=rows, change_baseline=("first_model_forecast" if previous_total is None else
                                                  "preceding_decision_forecast_or_initial_state"),
            decision_index=self.decision_index, capture_timing="before_return_before_action_execution",
            public_state=sim.to_jsonable(state),
            original_preset=sim.to_jsonable(self.preset_data),
            original_target_pools=sim.to_jsonable(self.preset.pools),
            original_target_vector=list(self.preset.flat),
            preset_fingerprint=self.preset.fingerprint,
            pool_identity_observation=self.identity_pools.snapshot(),
            evaluation_pool_order_basis=("unique_target_projection" if self.pool_order_ready
                                         else "estimated_from_preset_catalogue"),
            legal_actions=sim.to_jsonable(actions),
            tracker_public_observation={
                "route_candidates": sim.to_jsonable(self.route_candidates),
                "coins_uncertain": self.coins_uncertain,
                "route_estimated": self.route_estimated,
                "pending_event": sim.to_jsonable(self.pending_event),
                "pending_source": sim.to_jsonable(self.pending_source),
                "source_observation": self.source_observation,
                "pending_source_observation": self.pending_source_observation,
            },
            versions=self.model.versions,
        )
        if self.collector and self.collector.enabled:
            self.collector.model_decision(record)
        self.decision_output.publish(state, decision, labels, self.identity_pools.snapshot, forecast=forecast)
        return decision

    @property
    def last_decision(self):
        return self.decision_output.last_decision

    def close_potential_page(self):
        """End this offer so an identical following reward is a new page."""
        self._current_cards = None
        self._page_key = None
        self.selected_page_index = None

    def selected(self, potential):
        index = potential.index + 1
        item = self._current_cards[index - 1]
        if self.selected_page_index == index:
            return
        if item["rarity_class"] == "core":
            self.selected_page_index = index
            return
        state = sim._select(self.state, index)
        self.holdings.take(item, potential)
        self._route = replace(self._route, state=replace(state, **self.holdings.projection()))
        self.selected_page_index = index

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
        if route.pending_source_observation is not None:
            pending = MappingProxyType(dict(route.pending_source_observation, action_confirmed=True))
            route = replace(route, pending_source_observation=pending)
        self._route = route
        self.decision_output.restore(forecast)
        self._event_preview = None
