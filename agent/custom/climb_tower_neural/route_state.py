        return len({(node, k) for node, k, *_ in self.candidates}) == 1 and not self.estimated
def _route_observations(route: RouteState, phase, coins, observed_event=None):
                if desc[3] != phase:
def prepare_route(before: RouteState, phase, coins, observed_event=None) -> RouteObservation:
    candidates, recovery_reason, skipped = _route_observations(before, phase, coins, observed_event)
    if not candidates:
        raise ValueError(f"神经网络已尝试重新定位路线，仍无法对应当前页面：{phase}，route node={current.node}")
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
