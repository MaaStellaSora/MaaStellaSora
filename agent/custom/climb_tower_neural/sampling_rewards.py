from .event_rules import has_potential_reward
        mapping = event["choice"]["event_mapping"]
        records["potential_reward_pending"] = bool(selection and not records.get("reward_boundary_seen")
            and has_potential_reward(mapping["event"], mapping["option"]))
