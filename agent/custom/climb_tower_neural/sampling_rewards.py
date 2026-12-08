from .event_rules import has_potential_reward
        signature = (candidates, consistent, conflicts, data.current_coin, data.refresh_cost, owned_history)
        # The model aligns the route after this offer read; its decision carries the floor.
            coin=data.current_coin, refresh_price=data.refresh_cost, floor=None,
            floor_basis="offer_recorded_before_action_route",
        mapping = event["choice"]["event_mapping"]
        records["potential_reward_pending"] = bool(selection and not records.get("reward_boundary_seen")
            and has_potential_reward(mapping["event"], mapping["option"]))
