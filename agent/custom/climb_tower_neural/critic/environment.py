"""Public potential actions for compact model inputs."""
from __future__ import annotations

from .vendor import stella_sim as sim

PublicState = sim.PublicState
Action = sim.Action
score = sim.score


def wallet_covers(coins, outcomes):
    """The live wallet reader accepts only nonnegative balances, whatever the event draws."""
    return all(not n or coins + delta >= 0 for n, _d, delta, _kind, _scope in outcomes)
