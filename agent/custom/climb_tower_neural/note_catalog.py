NOTE_PURCHASE_LIMIT = 99
def has_purchase_capacity(count):
    """Check the current balance, since a credited purchase may cross the limit."""
    return count < NOTE_PURCHASE_LIMIT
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
