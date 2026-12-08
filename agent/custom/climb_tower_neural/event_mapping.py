"""Match a live tower menu to localized game event and option identities."""
from functools import lru_cache
from itertools import combinations, permutations
import json
import re
import unicodedata

from .event_rules import QUIZZES, RULES
from .language import normalize_language
from .paths import data_path


def quiz_correct_option(event_id):
    return QUIZZES[event_id]["correct_option_id"]
TEXT = json.loads(data_path("event_text.json").read_text(encoding="utf-8"))
TOKEN = re.compile(r"<sprite\b[^>]*>|\{\d+\}%?|[0-9]+%?|[^\W_]|%")
MINIMUM_SCORE = .74
MINIMUM_LEAD = .16
GLYPH_COST = 4
NUMBER_COST = 4 * GLYPH_COST


@lru_cache(maxsize=4096)
def _tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple(TOKEN.findall(re.sub(r"(?<=[0-9}])\s+%", "%", normalized)))


def _weight(token):
    return NUMBER_COST if token[0].isdigit() or token.startswith("{") else GLYPH_COST


@lru_cache(maxsize=4096)
def _repeated_runs(tokens):
    """An adjacent duplicate OCR fragment can be dropped as one edit."""
    return tuple(tuple(width for width in range(2, end // 2 + 1)
                       if tokens[end - width:end] == tokens[end - 2 * width:end - width])
                 for end in range(1, len(tokens) + 1))


def _alignment(live, expected, *, ignore_number_values=False):
    # A sprite can account for one spurious glyph at its position. Extra
    # characters still incur edit cost so a sprite cannot erase real words.
    live_costs = tuple(map(_weight, live))
    repeats = _repeated_runs(live)
    previous = [0]
    for index, cost in enumerate(live_costs, 1):
        best = previous[-1] + cost
        for width in repeats[index - 1]:
            best = min(best, previous[index - width] + GLYPH_COST)
        previous.append(best)
    scale = 0
    for token in expected:
        if token.startswith("<sprite"):
            row = previous.copy()
            for index, cost in enumerate(live_costs):
                if cost == GLYPH_COST:
                    row[index + 1] = min(row[index + 1], previous[index] + 1)
        else:
            cost = _weight(token)
            scale += cost
            row = [previous[0] + cost]
            for index, live_token in enumerate(live):
                numeric_slot = token.startswith("{") or (ignore_number_values and token[0].isdigit())
                same = (token == live_token or numeric_slot and live_token[0].isdigit()
                        and token.endswith("%") == live_token.endswith("%"))
                substitution = 0 if same else max(cost, live_costs[index])
                best = min(previous[index + 1] + cost, row[-1] + live_costs[index], previous[index] + substitution)
                for width in repeats[index]:
                    best = min(best, row[index + 1 - width] + GLYPH_COST)
                row.append(best)
        previous = row
    return previous[-1], scale


@lru_cache(maxsize=8192)
def _similarity(observed, official):
    live, expected = _tokens(observed), _tokens(official)
    if not live or not expected:
        return 0.
    if live == expected:
        return 1.
    cost, scale = _alignment(live, expected)
    return max(0., 1. - cost / scale) if scale else 0.


def _conflicting_numbers(observed, official):
    """Ask for a fresh read when an otherwise clean line says a different number."""
    live, expected = _tokens(observed), _tokens(official)
    actual = [token for token in live if token[0].isdigit()]
    wanted = [token for token in expected if _weight(token) == NUMBER_COST]
    if len(actual) != len(wanted) or not any(a != b and not b.startswith("{") for a, b in zip(actual, wanted)):
        return False
    if any(a.endswith("%") != b.endswith("%") for a, b in zip(actual, wanted)):
        return False
    cost, _ = _alignment(live, expected, ignore_number_values=True)
    return cost <= GLYPH_COST + sum(token.startswith("<sprite") for token in expected)


@lru_cache(maxsize=None)
def _menus(count, language):
    catalogue = TEXT[language]
    menus = [(int(event), tuple(ids)) for event, ids in RULES["menus"].items() if len(ids) == count]
    for menu in RULES["note_menus"]:
        if menu["visible_count"] == count:
            required = tuple(menu["required_options"])
            menus.extend((menu["event_id"], (*required, *extra))
                         for extra in combinations(menu["optional_options"], count - len(required)))
    for event, quiz in QUIZZES.items():
        correct = quiz["correct_option_id"]
        others = [int(option) for option in catalogue["options"] if int(option) // 100 == event
                  and int(option) != correct]
        menus.extend((event, (correct, *extra)) for extra in combinations(others, count - 1))
    return tuple(menus)


def _closest(text, variants):
    return max((_similarity(text, variant) for variant in variants), default=0.)


def _rank_menu(choices, question, language):
    """Rank distinct assignments using only text visible in this frame."""
    catalogue = TEXT.get(language)
    if catalogue is None or len(choices) < 2:
        return [], 0
    sets = _menus(len(choices), language)
    if not sets:
        return [], 0
    weight = bool(_tokens(question)) + sum(bool(_tokens(choice.text)) + 2 * bool(_tokens(choice.consequence))
                                           for choice in choices)
    if not weight:
        return [], 0
    option_ids = {oid for _, ids in sets for oid in ids}
    options = catalogue["options"]
    scores = [{oid: (_closest(choice.text, options[str(oid)]["labels"])
                    + 2 * _similarity(choice.consequence, options[str(oid)]["consequence"]))
               for oid in option_ids} for choice in choices]
    question_scores = {event: _closest(question, catalogue["questions"][str(event)]) for event, _ in sets}
    ranked = {}
    for event, ids in sets:
        for order in permutations(ids):
            score = (question_scores[event] + sum(row[oid] for row, oid in zip(scores, order))) / weight
            # Wrong quiz answers share their displayed reward. Only the
            # displayed position of the configured correct answer is acted on.
            key = ((event, order.index(QUIZZES[event]["correct_option_id"])) if event in QUIZZES
                   else (event, order))
            old = ranked.get(key)
            if old is None or score > old[0]:
                ranked[key] = score, event, order
    return sorted(ranked.values(), key=lambda row: row[0], reverse=True), weight


def match_event(choices, *, question, language):
    """Return the game event ID and a mapping from visible rows to option IDs."""
    language = normalize_language(language)
    ranked, weight = _rank_menu(choices, question, language)
    if not ranked:
        return None
    score, event, order = ranked[0]
    # The shared rows do not add evidence for either assignment. Compare the
    # lead in points, rather than diluting it by the number of visible rows.
    if score < MINIMUM_SCORE or len(ranked) > 1 and (score - ranked[1][0]) * weight < MINIMUM_LEAD:
        return None
    options = TEXT[language]["options"]
    if any(_conflicting_numbers(choice.consequence, options[str(oid)]["consequence"])
           for choice, oid in zip(choices, order)):
        return None
    if event in QUIZZES:
        correct = QUIZZES[event]["correct_option_id"]
        return event, {order.index(correct): correct}
    return event, dict(enumerate(order))


def note_descriptor(option_id):
    """Retain actual note effects even when the current objective ignores them."""
    return deepcopy(RULES["note_effects"].get(str(option_id)))
def compatible_questions(previous, current):
    """Reject a changed dialogue when both frames carry question text."""
    return not previous or not current or _similarity(current, previous) >= MINIMUM_SCORE
