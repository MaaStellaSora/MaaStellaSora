"""Turn the same end-of-run adjustments used by the model into actionable changes."""
from dataclasses import dataclass

import numpy as np

from ..critic.environment import sim
from ..language import normalize_language
from ..note_catalog import load_rules as note_catalog
from . import _features as ft
from .note_rules import NOTE_IDS, load_rules


@dataclass(frozen=True, slots=True)
class Adjustment:
    before: int | tuple[int, ...]
    after: int | tuple[int, ...]
    used: int
    limit: int
    changes: tuple[tuple[str, int, int], ...]  # display name, original count, signed change


def effective_potentials(state):
    return 6 + sim.score(state)  # Six initial core levels.


def _changes(rows, used):
    """Spend exactly the same amount on both sides, using the largest balances first."""
    for sign in (-1, 1):
        left = used
        for name, start, balance in sorted(rows, key=lambda row: -sign * row[2]):
            if not left or sign * balance <= 0:
                break
            amount = min(left, sign * balance)
            yield name, start, sign * amount
            left -= amount


def potential_adjustment(tracker):
    field = tracker.name_index.name_field
    party = {member["role"]: member[field] for member in tracker.preset_data["party"]}
    rows = []
    for (role, identity), level in tracker.holdings.levels().items():
        card = tracker.catalogue[identity]
        title = tracker.provisional_matcher.display_names.get((role, identity)) or card[field]
        # Every held card keeps one level, including unmarked cards.
        rows.append((f"{party[role]}·{title}", level, max(1, card["target_level"]) - level))
    give = sum(-delta for _, _, delta in rows if delta < 0)
    take = sum(delta for _, _, delta in rows if delta > 0)
    used = ft.movable(give, take)
    score = effective_potentials(tracker.state)
    return Adjustment(score, score + used, used, ft.MOVES, tuple(_changes(rows, used)))


def concerto_adjustment(setup, counts, language, *, displayed_groups):
    """Materialize the minimum exchanges for the levels chosen by the network's settlement rule."""
    layout = load_rules().concerto_layout(setup)
    # Missing a group could make its required notes look like spare inventory.
    if np.count_nonzero(layout[:, 0]) < max(1, displayed_groups):
        return None
    spec = ft.setup(layout.tobytes())
    field = {"jp": "name_ja", "tw": "name_zh_tw"}.get(normalize_language(language), "name_zh")
    names = {row["id"]: row[field] for row in note_catalog()["notes"]}
    stock = np.asarray(counts, dtype=np.int16)[:, None]
    current = ft.current_levels(stock, spec)
    levels, moved = ft.settled(stock, spec, current=current)
    # The same note can satisfy several concertos. Keep the highest threshold, not their sum.
    required = (spec.asked[:, :, 0] * ft.thresholds(levels, spec)).max(0)
    rows = [(names[note], count, int(need) - count) for note, count, need in zip(NOTE_IDS, counts, required)]
    used = int(moved[0])
    return Adjustment(tuple(current[1][:, 0].tolist()), tuple(levels[:, 0].tolist()), used, ft.SWAPS,
                      tuple(_changes(rows, used)))
