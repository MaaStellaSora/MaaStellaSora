"""Project resolved route observations into research records."""


class RouteResearchEvidence:
    def __init__(self, collector):
        self.collector = collector

    def event_wallet_interval(self, coins_before, coins_after, combined_path):
        """Link the combined wallet change without assigning amounts to its sources."""
        collector = self.collector
        if not collector or not collector.enabled:
            return
        event = collector.event_record_context()
        before = event.get("wallet_before") or {}
        after = collector.last_wallet or {}
        if not (event.get("clicked") and before.get("coin_complete") and after.get("coin_complete")
                and before.get("coin") == coins_before and after.get("coin") == coins_after
                and combined_path()):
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

    def recovered(self, reason, phase, coins, *, previous, current, skipped):
        collector = self.collector
        if collector and collector.enabled:
            collector.emit("runtime_recovery", reason=reason,
                observed_phase=phase, observed_coins=int(coins) if coins is not None else None,
                wallet_observation_complete=coins is not None,
                previous_node=previous.node, previous_floor=previous.floor, previous_coins=previous.coins,
                recovered_node=current.node, recovered_floor=current.floor, route_basis="model_route_inference",
                skipped_observation_count=skipped, continued=True)
