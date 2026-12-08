def has_potential_reward(event_id, option_id):
    """Whether the selected rule can produce a following potential page."""
    outcomes = sim.EVENT_DATA[event_id][2][option_id][1]
    return any(n and rarity != "none" for n, _d, _coins, rarity, _scope in outcomes)
