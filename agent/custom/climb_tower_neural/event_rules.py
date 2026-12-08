"""Event effects shared by decisions, note accounting, and research records."""
from copy import deepcopy
import json

from .critic.vendor import stella_sim as sim
from .paths import data_path


RULES = json.loads(data_path("event_rules.json").read_text(encoding="utf-8"))
QUIZZES = {row["event_id"]: row for row in RULES["quiz_rules"]}


def note_descriptor(option_id):
    """Look up the modeled note effect without interpreting OCR wording."""
    return deepcopy(RULES["note_effects"].get(str(option_id)))


def quiz_correct_option(event_id):
    return QUIZZES[event_id]["correct_option_id"]


def has_potential_reward(event_id, option_id):
    """Whether the selected rule can produce a following potential page."""
    outcomes = sim.EVENT_DATA[event_id][2][option_id][1]
    return any(n and rarity != "none" for n, _d, _coins, rarity, _scope in outcomes)
