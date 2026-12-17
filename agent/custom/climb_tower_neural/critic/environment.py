"""Public potential actions for compact model inputs."""
from __future__ import annotations

from .vendor import stella_sim as sim

PublicState = sim.PublicState
Action = sim.Action
ModelGap = sim.ModelGap
score = sim.score


def legal_actions(state: PublicState) -> tuple[Action, ...]:
    """Modeled legal actions; no value threshold or baseline-action lock.

    The live wallet reader accepts nonnegative balances. Retain that same
    set of executable events when evaluating the next decision.
    """
    actions = sim.legal_actions(state)
    if state.phase == "EVENT":
        actions = tuple(a for a in actions if a.kind == "SKIP_EVENT" or all(
            n == 0 or state.coins + delta >= 0
            for n, _d, delta, _kind, _scope in sim.EVENT_DATA[state.eventId][2][a.index][1]))
    if not actions and state.phase != "END":
        raise ModelGap("NO_COVERED_ACTION", state.eventId)
    return actions
