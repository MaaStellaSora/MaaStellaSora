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


def awards_potential(event_id, option_id, *, coins_before, coins_after):
    """A direct card payout and the next battle have disjoint wallet deltas."""
    outcomes = sim.EVENT_DATA[event_id][2][option_id][1]
    possible = [(delta, kind) for n, _d, delta, kind, _scope in outcomes if n]
    if possible and all(kind != "none" for _, kind in possible):
        return True
    return coins_before is not None and any(kind != "none" and coins_before + delta == coins_after
                                             for delta, kind in possible)
