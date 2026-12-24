"""Numeric view of the shared disc catalogue."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any, Mapping

import numpy as np

from .. import note_catalog

NOTE_IDS = tuple(range(90011, 90024))
NOTE_INDEX = {note_id: index for index, note_id in enumerate(NOTE_IDS)}
COMMON_NOTE_IDS = tuple(note_catalog.note_ids()[name] for name in note_catalog.COMMON_MELODIES)
TOWER_NOTE_IDS = {tower: tuple(sorted(note_catalog.note_ids()[melody] for melody in pair))
                  for tower, pair in note_catalog.TOWER_ELEMENTS.items()}


def concerto_slot(disc_slot, group_index):
    """The model reserves two slots for each one-based main disc position."""
    return 2 * (disc_slot - 1) + group_index


@dataclass(frozen=True)
class ObservedConcerto:
    slot: int
    notes: tuple[int, ...]
    thresholds: tuple[int, ...]


@dataclass(frozen=True)
class NoteSetup:
    tower: str
    main_disc_ids: tuple[int | None, ...]
    lead_element: int | None = None
    observed_concertos: tuple[ObservedConcerto, ...] = ()


@dataclass(frozen=True)
class NoteRules:
    discs: Mapping[int, Mapping[str, Any]]
    secondary_by_group: Mapping[int, tuple[Mapping[str, Any], ...]]

    @cached_property
    def uniform_curves(self):
        """Level costs shared by all notes of a concerto, indexed by the visible tier."""
        curves = {}
        for rows in self.secondary_by_group.values():
            if not all(len(set(row["need"].values())) == 1 for row in rows):
                continue
            curve = tuple(next(iter(row["need"].values())) for row in rows)
            for row, count in zip(rows, curve):
                key = (len(row["need"]), row["level"], count)
                curves.setdefault(key, set()).add(curve)
        return {key: next(iter(values)) for key, values in curves.items() if len(values) == 1}

    def requirements(self, setup: NoteSetup):
        """Use the same six slots for the drop pool, model inputs and current score."""
        for disc_slot, disc in enumerate(setup.main_disc_ids, 1):
            if disc is None:
                continue
            for index, group in enumerate(self.discs[disc]["secondary_group_ids"]):
                slot = concerto_slot(disc_slot, index)
                for row in self.secondary_by_group[group]:
                    yield slot, row["level"], row["need"].items()
        for card in setup.observed_concertos:
            for level, count in enumerate(card.thresholds, 1):
                yield card.slot, level, tuple((note, count) for note in card.notes)

    def concerto_requirements(self, setup: NoteSetup, note_ids=NOTE_IDS):
        """Compile held bindings, retaining actual level rows separately from padding."""
        coordinates = {note: index for index, note in enumerate(note_ids)}
        needs = np.zeros((6, 5, 13), dtype=np.int64)
        levels = np.zeros((6, 5), dtype=np.int64)
        present = np.zeros(6, dtype=bool)
        for slot, level, need in self.requirements(setup):
            present[slot] = True
            levels[slot, level - 1] = level
            for note, count in need:
                needs[slot, level - 1, coordinates[note]] = count
        return needs, levels, present

    def concerto_levels(self, notes, setup: NoteSetup):
        needs, available, present = self.concerto_requirements(setup)
        return highest_concerto_levels(notes, needs, available)[present]


def highest_concerto_levels(notes, requirements, available_levels):
    """Reduce real catalogue levels for a single stock or a batch of stocks."""
    passed = (np.asarray(notes)[..., None, None, :] >= requirements).all(-1)
    return (passed * available_levels).max(-1)


@lru_cache(maxsize=1)
def load_rules() -> NoteRules:
    catalog = note_catalog.load_rules()
    note_ids = note_catalog.note_ids()
    groups = {}
    for key, levels in catalog["concerto_groups"].items():
        group = int(key)
        groups[group] = tuple({
            "level": row["level"],
            "need": {note_ids[name]: count for name, count in row["need"].items()},
        } for row in levels)
    return NoteRules(discs={disc["id"]: disc for disc in catalog["discs"]},
                     secondary_by_group=groups)
