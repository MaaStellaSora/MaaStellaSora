"""Public note pools and the exact posterior allocation prior."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

from .note_rules import COMMON_NOTE_IDS, NOTE_IDS, NOTE_INDEX, TOWER_NOTE_IDS, NoteSetup, load_rules


NOTE_COORDINATES = tuple(range(len(NOTE_IDS)))
ZERO_NOTES = (0,) * len(NOTE_IDS)
EARLY_FLOORS = (1, 3, 4)
MIDDLE_FLOORS = (7, 8, 10, 11)
LATE_FLOORS = (14, 15, 17, 18)
BOSS_FLOORS = (6, 13, 20)
BONUS_BUDGET_SUPPORT = (2, 3, 4)
COMMON_DROP = tuple(NOTE_INDEX[note] for note in COMMON_NOTE_IDS)
TOWER_DROPS = {tower: (*COMMON_DROP, *(NOTE_INDEX[note] for note in notes))
               for tower, notes in TOWER_NOTE_IDS.items()}
ELEMENT_TO_NOTE = {1: 7, 2: 8, 3: 10, 4: 9, 5: 11, 6: 12}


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
    needed = {NOTE_INDEX[note] for _, _, need in rules.requirements(setup) for note, _ in need}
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
    opening_issued: bool = False


@lru_cache(maxsize=1)
def allocation_prior():
    """Uniform budget, then uniform positions within each eligible stage."""
    late = tuple(combinations(LATE_FLOORS, 2))
    rows = []
    for total in BONUS_BUDGET_SUPPORT:
        early = EARLY_FLOORS if total == 4 else (None,)
        middle = MIDDLE_FLOORS if total >= 3 else (None,)
        mass = Fraction(1, len(BONUS_BUDGET_SUPPORT) * len(early) * len(middle) * len(late))
        rows.extend((NoteLatent(total, e, m, pair), mass) for e, m, pair in product(early, middle, late))
    return tuple(rows)


def boss_success_probability(latent: NoteLatent) -> Fraction:
    return Fraction(1) if latent.boss_need_recovery else Fraction(51, 100)


def ordinary_package_count(latent: NoteLatent, floor: int) -> int:
    if floor in EARLY_FLOORS:
        return 1 + int(floor == latent.early_extra_floor)
    if floor in MIDDLE_FLOORS:
        return 1 + int(floor == latent.middle_extra_floor)
    if floor in LATE_FLOORS:
        return 1 + int(floor in latent.late_extra_floors)
    raise ValueError(f"Not a nonboss battle floor: {floor}")
