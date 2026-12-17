"""Public note pools and the exact posterior allocation prior."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from ........critic.rules import BATTLE_ROUTE as BATTLE_FLOORS
from ..note_rules import COMMON_NOTE_IDS, NOTE_IDS, NOTE_INDEX, TOWER_ELEMENTS, NoteSetup, load_rules


NOTE_COORDINATES = tuple(range(len(NOTE_IDS)))
ZERO_NOTES = (0,) * len(NOTE_IDS)
EARLY_FLOORS, EARLY_WEIGHTS = (1, 3, 4), (2, 2, 1)
MIDDLE_FLOORS, MIDDLE_WEIGHTS = (7, 8, 10, 11), (2, 3, 3, 2)
LATE_FLOORS, LATE_WEIGHTS = (14, 15, 17, 18), (4, 4, 3, 3)
BOSS_FLOORS = (6, 13, 20)
BONUS_BUDGET_SUPPORT = (2, 3, 4)
COMMON_DROP = tuple(NOTE_INDEX[note] for note in COMMON_NOTE_IDS)
TOWER_DROPS = {tower: (*COMMON_DROP, *(NOTE_INDEX[note] for note in notes))
               for tower, notes in TOWER_ELEMENTS.items()}
ELEMENT_TO_NOTE = {1: 7, 2: 8, 3: 10, 4: 9, 5: 11, 6: 12}


def note_coordinate(note: int) -> int:
    """Normalize a canonical coordinate or an explicit protocol note ID."""
    coordinate = NOTE_INDEX.get(note, note)
    if type(note) is not int or coordinate not in NOTE_COORDINATES:
        raise ValueError(f"Unknown note identity: {note}")
    return coordinate


@dataclass(frozen=True)
class NotePools:
    D: tuple[int, ...]
    C: tuple[int, ...]


def pools_for(setup: NoteSetup) -> NotePools:
    """Static catalogue demand union; research only filters new random drops."""
    drop = TOWER_DROPS[setup.tower]
    lead_note = ELEMENT_TO_NOTE.get(setup.lead_element)
    if lead_note in drop[len(COMMON_DROP):]:
        drop = (*COMMON_DROP, lead_note)
    rules = load_rules()
    needed = {note_coordinate(int(note))
        for disc in setup.main_disc_ids
        for group_id in rules.discs[int(disc)]["secondary_group_ids"]
        for row in rules.secondary_by_group[int(group_id)] for note in row["need"]}
    preferred = tuple(note for note in drop if note in needed)
    return NotePools(tuple(drop), preferred)


@dataclass(frozen=True)
class NoteLatent:
    bonus_budget: int | None = None
    early_extra_floor: int | None = None
    middle_extra_floor: int | None = None
    late_extra_floors: tuple[int, ...] = ()
    boss_need_recovery: bool = False
    surprise_used: int = 0
    surprise_failures: int = 0
    type_counts_B: tuple[int, ...] = ZERO_NOTES
    type_counts_E: tuple[int, ...] = ZERO_NOTES
    supply_issued: bool = False
    opening_issued: bool = False

@lru_cache(maxsize=1)
def allocation_prior():
    """Exact102-position prior for the public posterior, with sharedT intact."""
    late = defaultdict(Fraction)
    for i, first in enumerate(LATE_FLOORS):
        for j, second in enumerate(LATE_FLOORS):
            if i != j:
                late[tuple(sorted((first, second)))] += Fraction(LATE_WEIGHTS[i], 14) * Fraction(LATE_WEIGHTS[j], 14-LATE_WEIGHTS[i])
    rows = []
    for total in BONUS_BUDGET_SUPPORT:
        early = tuple(zip(EARLY_FLOORS, map(lambda w: Fraction(w, 5), EARLY_WEIGHTS))) if total == 4 else ((None, Fraction(1)),)
        middle = tuple(zip(MIDDLE_FLOORS, map(lambda w: Fraction(w, 10), MIDDLE_WEIGHTS))) if total >= 3 else ((None, Fraction(1)),)
        for e, pe in early:
            for m, pm in middle:
                for positions, pl in sorted(late.items()):
                    rows.append((NoteLatent(total, e, m, positions), pe*pm*pl/3))
    return tuple(rows)


def boss_success_probability(latent: NoteLatent) -> Fraction:
    return Fraction(1) if latent.boss_need_recovery else Fraction(3, 5)


def ordinary_package_count(latent: NoteLatent, floor: int) -> int:
    if floor in EARLY_FLOORS:
        return 1 + int(floor == latent.early_extra_floor)
    if floor in MIDDLE_FLOORS:
        return 1 + int(floor == latent.middle_extra_floor)
    if floor in LATE_FLOORS:
        return 1 + int(floor in latent.late_extra_floors)
    raise ValueError(f"Not a nonboss battle floor: {floor}")
