"""Route observations from public tower pages and wallet evidence."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction

from .critic.environment import sim
from .critic.rules import SHOP_FLOORS
from .event_rules import awards_potential


EVENT_REWARD_BASIS = "recognized_event_option_and_reward_page"


@dataclass(frozen=True, slots=True)
class RouteState:
    state: sim.PublicState
    candidates: tuple[tuple[int, int, tuple[tuple[int, int, Fraction], ...], Fraction], ...]
    pending_event: tuple[int, int] | None = None
    pending_source: sim.Source | None = None
    source_basis: str | None = None  # What attributes the open reward page.
    coins_uncertain: bool = False
    estimated: bool = False

    @property
    def ready(self):
        return len({(node, k) for node, k, *_ in self.candidates}) == 1 and not self.estimated

    @property
    def event_reward_page(self):
        return self.state.phase == "PAGE" and self.source_basis == EVENT_REWARD_BASIS

    def reward_source(self, data):
        """Classify a preloaded offer without advancing the route or consuming the choice."""
        if data.core_potential:
            return "core"
        if data.params.potential_source != "default":
            return data.params.potential_source
        if self.event_reward_page:
            return "event"
        if self.pending_event and awards_potential(
                *self.pending_event, coins_before=None if self.coins_uncertain else self.state.coins,
                coins_after=data.current_coin):
            return "event"
        return "level_up" if data.level_upped else "unknown"

    def event_location(self):
        confirmed = self.ready
        return dict(floor=self.state.floor if confirmed else None, floor_confirmed=confirmed,
                    floor_candidates=sorted({sim.ROUTE[node - 2][1] for node, *_ in self.candidates}))

    def _seen_after(self, eid):
        # The default event (121) can repeat, but still counts as seen.
        return tuple(sorted({*self.state.seen, eid}))

    def displayed_event(self, eid, option_ids):
        """Project the menu on screen; option 0 is the simulator's implicit skip."""
        return replace(self, state=replace(self.state, phase="EVENT", eventId=eid,
            eventOptions=(*sorted(set(option_ids) - {0}), 0), seen=self._seen_after(eid)))

    def selected_event(self, eid, oid):
        outcomes = sim.EVENT_DATA[eid][2][oid][1]
        kinds = {(kind, scope) for n, _d, _delta, kind, scope in outcomes if n and kind != "none"}
        pending_source = None
        if len(kinds) == 1:
            kind, scope = next(iter(kinds))
            pending_source = sim.Source(kind, "main" if scope == "main" else "bound" if scope == "support_random" else "any",
                                        2 if scope == "support_random" else 0)
        state = replace(self.state, phase="ADVANCE", eventId=0, eventOptions=(),
                        seen=self._seen_after(eid), source=None, offer=())
        return replace(self, state=state, pending_event=(eid, oid), pending_source=pending_source, source_basis=None)


@dataclass(frozen=True, slots=True)
class RouteObservation:
    route: RouteState
    recovery_reason: str | None = None
    skipped: int = 0
    wallet_positions: frozenset[tuple] = frozenset()


def event_coin_deltas(pending_event):
    if pending_event is None:
        return ((0, Fraction(1)),)
    eid, oid = pending_event
    rows = sim.EVENT_DATA[eid][2][oid][1]
    result = defaultdict(Fraction)
    for n, d, delta, _kind, _scope in rows:
        result[delta] += Fraction(n, d)
    return tuple(result.items())


def _route_observations(route: RouteState, phase, coins, observed_event=None):
    """Match the page, crossing missed boundaries only when needed."""
    frontier = defaultdict(Fraction)
    for node, k, c_belief, route_probability in route.candidates:
        for g, f, prior in c_belief:
            frontier[node, k, g, f] += route_probability * prior
    skipped = 0
    cold_event = phase == "EVENT_DRAW" and route.state.floor == 0 and route.coins_uncertain
    coin_deltas = event_coin_deltas(route.pending_event) if not route.coins_uncertain else ()
    cold_positions = defaultdict(lambda: defaultdict(Fraction))
    cold_skipped = None
    while frontier:
        exact = defaultdict(lambda: defaultdict(Fraction))
        matching = defaultdict(lambda: defaultdict(Fraction))
        following = defaultdict(Fraction)
        for (node, k, g, f), prior in frontier.items():
            for probability, desc, latent in sim._coin_paths(node, k, g, f, route.state.seen):
                mass = prior * probability
                # The gated 650 gamble can only be generated before the
                # first shop. Its observed menu rules out all later events.
                if observed_event == 105 and desc[1] >= SHOP_FLOORS[0]:
                    continue
                if desc[3] != phase:
                    if desc[3] != "END":
                        following[(desc[0], desc[2], *latent)] += mass
                    continue
                matching[desc][latent] += mass
                if cold_event:
                    cold_positions[desc][latent] += mass
                    following[(desc[0], desc[2], *latent)] += mass
                if skipped == 0:
                    for delta, event_probability in coin_deltas:
                        if route.state.coins + delta + desc[4] == coins:
                            exact[desc][latent] += mass * event_probability
        if exact:
            return exact, None, 0
        if matching:
            if cold_event:
                if cold_skipped is None:
                    cold_skipped = skipped
                frontier = following
                skipped += 1
                continue
            reason = "route_observation_gap" if skipped else "wallet_delta_unattributed"
            return matching, reason, skipped
        frontier = following
        skipped += 1
    if cold_positions:
        return cold_positions, "route_observation_gap", cold_skipped
    return {}, None, skipped


def prepare_route(before: RouteState, phase, coins, observed_event=None) -> RouteObservation:
    """Calculate route and wallet evidence against the provided public state."""
    current = before.state
    if phase == "SHOP_UNSEEN" and current.phase == "SHOP":
        state = current if coins is None else replace(current, coins=int(coins))
        return RouteObservation(replace(before, state=state, coins_uncertain=coins is None))
    candidates, recovery_reason, skipped = _route_observations(before, phase, coins, observed_event)
    if not candidates:
        raise ValueError(f"神经网络已尝试重新定位路线，仍无法对应当前页面：{phase}，route node={current.node}")
    if coins is None and recovery_reason == "wallet_delta_unattributed":
        recovery_reason = "wallet_not_observed"
    wallet_positions = frozenset(candidates) if not recovery_reason and before.pending_event is not None else frozenset()
    desc, masses = max(candidates.items(), key=lambda item: sum(item[1].values()))
    # An optional floor-1 event and the floor-2 event can have identical
    # wallets. Preserve both positions until later screens distinguish them.
    total_probability = sum(sum(row.values()) for row in candidates.values())
    route_candidates = tuple(
        (position[0], position[2],
         tuple((*latent, p/sum(rows.values())) for latent, p in sorted(rows.items())),
         sum(rows.values())/total_probability)
        for position, rows in sorted(candidates.items())
    )
    positions = {(row[0], row[1]) for row in route_candidates}
    # A wallet correction can leave coin attribution unknown while the
    # next observed boundary identifies one route position without skips.
    route_estimated = skipped > 0 or len(positions) != 1
    if len(positions) == 1:
        # Non-event decisions consume state.cBel without a routes argument.
        # Retain every compatible wallet outcome at this known position.
        masses = defaultdict(Fraction)
        for latent_masses in candidates.values():
            for latent, probability in latent_masses.items():
                masses[latent] += probability
    total = sum(masses.values())
    belief = tuple((*key, p/total) for key, p in sorted(masses.items()))
    node, floor, k, _phase, _delta, shop = desc
    kw = dict(node=node, floor=floor, k=k, phase=phase,
              coins=current.coins if coins is None else int(coins), cBel=belief,
              source=sim.Source() if phase == "DRAW" else None, offer=())
    if phase == "SHOP_UNSEEN":
        kw.update(shopOrdinal=shop, firstInitial=shop == 1, paidIndex=0, shopReturnPhase="ADVANCE")
    # Reaching a new route boundary also ends the preceding event's
    # possible card reward. In particular, a core page can follow the
    # coin-only outcome of a random event before the next normal draw.
    source_basis = None
    if phase == "DRAW":
        source_basis = "route_recovery_estimate" if recovery_reason else "observed_natural_reward_route"
    route = replace(before, state=replace(current, **kw), candidates=route_candidates,
                    pending_event=None, pending_source=None, source_basis=source_basis,
                    coins_uncertain=coins is None, estimated=route_estimated)
    return RouteObservation(route, recovery_reason, skipped, wallet_positions)
