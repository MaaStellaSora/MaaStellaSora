"""Immutable public roots and visible action semantics."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from ........critic.vendor import stella_sim as sim
from ........event_rules import note_descriptor
from ........note_catalog import note_ids

from ..note_rules import NoteSetup
from .world_aux import ShopGood


@cache
def _note_outcomes(option_id):
    """Project the live event rule onto the Actor's numeric branch fields."""
    empty = dict(note_payment=0, specified_note=None, specified_count=0, random_note_count=0)
    effect = note_descriptor(option_id)
    if effect is None:
        return ((1, empty),)
    applied = empty.copy()
    count = effect["count"]
    if effect["operation"] == "spend":
        applied["note_payment"] = count
    elif effect["selection"] == "specified":
        applied.update(specified_note=note_ids()[effect["melody"]], specified_count=count)
    else:
        applied["random_note_count"] = count
    chance = Fraction(*effect["probability"])
    return tuple((p, fields) for p, fields in ((1 - chance, empty), (chance, applied)) if p)


def event_branches(event_id: int, option_id: int):
    """Use the live R4 event marginal and the shared note effects."""
    outcomes = sim.EVENT_DATA[event_id][2][option_id][1]
    note_outcomes = _note_outcomes(option_id)
    return tuple(
        {"p": Fraction(n, d) * p, "coin_delta": delta, "rarity": rarity, **note_fields}
        for n, d, delta, rarity, _scope in outcomes if n
        for p, note_fields in note_outcomes
    )

@dataclass(frozen=True, slots=True)
class JointRoot:
    core: sim.PublicState
    notes: tuple[int, ...]
    setup: NoteSetup
    concerto_weight: float
    full_stock: tuple[ShopGood, ...] = ()
    shelf_generation: int = 0
    shelf_cause: str = ""
    event_menu_complete: bool = True
