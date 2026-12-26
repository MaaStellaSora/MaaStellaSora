"""Project resolved route observations into research records."""
from .critic.environment import sim
from .route_state import event_coin_deltas


def _event_and_battle_paid_together(before, coins, positions):
    """Whether one route reaching these positions explains the wallet with both sources."""
    deltas = event_coin_deltas(before.pending_event)
    for node, k, belief, _route_probability in before.candidates:
        for g, f, _prior in belief:
            for _probability, desc, _latent in sim._coin_paths(node, k, g, f, before.state.seen):
                if (desc in positions and any(kind == "BATTLE" for kind, _, _ in sim.ROUTE[node - 1 : desc[0] - 1])
                        and any(before.state.coins + delta + desc[4] == coins for delta, _ in deltas)):
                    return True
    return False


class RouteResearchEvidence:
    def __init__(self, collector):
        self.collector = collector

    def observe(self, before, observed, phase, coins):
        """Record a recovered position, or an event and battle sharing one wallet change."""
        if not self.collector or not self.collector.enabled:
            return
        if observed.recovery_reason:
            self._recovered(before.state, observed, phase, coins)
        elif observed.wallet_positions:
            self._event_wallet_interval(before, observed, coins)

    def _event_wallet_interval(self, route, observed, coins_after):
        """Link the combined wallet change without assigning amounts to its sources."""
        collector, coins_before = self.collector, route.state.coins
        event = collector.event_record_context()
        before = event.get("wallet_before") or {}
        after = collector.last_wallet or {}
        if not (event.get("clicked") and before.get("coin_complete") and after.get("coin_complete")
                and before.get("coin") == coins_before and after.get("coin") == coins_after
                and _event_and_battle_paid_together(route, coins_after, observed.wallet_positions)):
            return
        collector.emit("wallet_interval_observed", source_type="combined_interval",
            interval_basis="event_then_battle_without_intermediate_wallet_capture",
            complete=True, independently_observed=False, analysis_eligible=False, probability_eligible=False,
            analysis_exclusion_reason="combined_sources_not_separable",
            coins_before=coins_before, coins_after=coins_after, delta=coins_after-coins_before,
            before_wallet_observation_id=before.get("record_id"),
            after_wallet_observation_id=after.get("record_id"),
            event_choice_record_id=event.get("choice_record_id"),
            event_click_record_id=event.get("click_record_id"),
            event_id=event.get("event_id"))

    def _recovered(self, previous, observed, phase, coins):
        current = observed.route.state
        self.collector.emit("runtime_recovery", reason=observed.recovery_reason,
            observed_phase=phase, observed_coins=int(coins) if coins is not None else None,
            wallet_observation_complete=coins is not None,
            previous_node=previous.node, previous_floor=previous.floor, previous_coins=previous.coins,
            recovered_node=current.node, recovered_floor=current.floor, route_basis="model_route_inference",
            skipped_observation_count=observed.skipped, continued=True)
