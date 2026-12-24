"""Public potential actions for compact model inputs."""
from __future__ import annotations

from .vendor import stella_sim as sim

PublicState = sim.PublicState
Action = sim.Action
ModelGap = sim.ModelGap
score = sim.score


def wallet_covers(coins, outcomes):
    """The live wallet reader accepts only nonnegative balances, whatever the event draws."""
    return all(not n or coins + delta >= 0 for n, _d, delta, _kind, _scope in outcomes)


def legal_actions(state: PublicState) -> tuple[Action, ...]:
    """Modeled legal actions; no value threshold or baseline-action lock."""
    actions = sim.legal_actions(state)
    if state.phase == "EVENT":
        options = sim.EVENT_DATA[state.eventId][2]
        actions = tuple(a for a in actions if a.kind == "SKIP_EVENT" or wallet_covers(state.coins, options[a.index][1]))
    if not actions and state.phase != "END":
        raise ModelGap("NO_COVERED_ACTION", state.eventId)
    return actions
