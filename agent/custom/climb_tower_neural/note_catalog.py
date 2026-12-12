"""Shared note identities for screen observations, inventory and model inputs."""
from functools import lru_cache
import json

from .paths import data_path


# The inventory reader and ledger use this order. The model indexes by game ID,
# whose six elemental notes have a different order.
MELODIES = tuple("melody_of_" + name for name in (
    "pummel", "luck", "burst", "stamina", "focus", "skill", "ultimate",
    "ignis", "umbra", "aqua", "ventus", "lux", "terra",
))
COMMON_MELODIES = MELODIES[:7]
NOTE_PURCHASE_LIMIT = 99
TOWER_ELEMENTS = {
    "光土": ("melody_of_lux", "melody_of_terra"),
    "水风": ("melody_of_aqua", "melody_of_ventus"),
    "火暗": ("melody_of_ignis", "melody_of_umbra"),
}
TOWERS_BY_MELODIES = {frozenset(pair): tower for tower, pair in TOWER_ELEMENTS.items()}


def tower_from_melodies(melodies):
    return TOWERS_BY_MELODIES.get(frozenset(melodies))


def visible_melodies_for_tower(tower):
    return COMMON_MELODIES + TOWER_ELEMENTS[tower]


def has_purchase_capacity(count):
    """Check the current balance, since a credited purchase may cross the limit."""
    return count < NOTE_PURCHASE_LIMIT


@lru_cache(maxsize=1)
def load_rules():
    return json.loads(data_path("note_rules.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def note_ids():
    return {row["melody"]: int(row["id"]) for row in load_rules()["notes"]}


@lru_cache(maxsize=1)
def melodies_by_id():
    return {note: melody for melody, note in note_ids().items()}


TOWER_NAMES = {
    "光土": "light_earth",
    "水风": "water_wind",
    "火暗": "fire_dark",
}


def model_tower_elements():
    ids = note_ids()
    return {TOWER_NAMES[name]: tuple(sorted(ids[melody] for melody in pair))
            for name, pair in TOWER_ELEMENTS.items()}
