"""Numeric view of the shared disc catalogue."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from ....... import note_catalog

NOTE_IDS = tuple(range(90011, 90024))
NOTE_INDEX = {note_id: index for index, note_id in enumerate(NOTE_IDS)}
COMMON_NOTE_IDS = tuple(note_catalog.note_ids()[name] for name in note_catalog.COMMON_MELODIES)
TOWER_ELEMENTS = note_catalog.model_tower_elements()


@dataclass(frozen=True)
class NoteSetup:
    tower: str
    main_disc_ids: tuple[int, ...]
    lead_element: int | None = None


@dataclass(frozen=True)
class NoteRules:
    discs: Mapping[int, Mapping[str, Any]]
    secondary_by_group: Mapping[int, tuple[Mapping[str, Any], ...]]

    def concerto_requirements(self, main_disc_ids, note_ids=NOTE_IDS):
        """Compile held bindings, retaining actual level rows separately from padding."""
        coordinates = {note: index for index, note in enumerate(note_ids)}
        needs = np.zeros((6, 5, 13), dtype=np.int64)
        levels = np.zeros((6, 5), dtype=np.int64)
        present = np.zeros(6, dtype=bool)
        for disc_slot, disc in enumerate(main_disc_ids):
            for group_slot, group in enumerate(self.discs[disc]["secondary_group_ids"]):
                slot = disc_slot * 2 + group_slot
                present[slot] = True
                for row in self.secondary_by_group[group]:
                    level = int(row["level"])
                    levels[slot, level - 1] = level
                    for note, count in row["need"].items():
                        needs[slot, level - 1, coordinates[int(note)]] = int(count)
        return needs, levels, present

    def concerto_levels(self, notes, main_disc_ids):
        needs, available, present = self.concerto_requirements(main_disc_ids)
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
