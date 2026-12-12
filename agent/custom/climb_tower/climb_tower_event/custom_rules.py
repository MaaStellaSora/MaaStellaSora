import re
from typing import Callable
from maa.context import Context

from .models import EventInfo, Choice


CustomFunction = Callable[[Context, dict, EventInfo, list[Choice]], Choice | None]

CUSTOM_RULE_REGISTRY: dict[str, CustomFunction] = {}

def _match_regex(actual: str, pattern: str | list | tuple | None) -> bool:
    """Match case-insensitively; interpret invalid regular expressions literally."""
    if pattern is None or actual is None:
        return False

    if isinstance(pattern, (list, tuple)):
        return any(_match_regex(actual, item) for item in pattern)

    expr = str(pattern).strip()
    text = str(actual).strip()
    if not expr or not text:
        return False

    try:
        return re.search(expr, text, flags=re.IGNORECASE) is not None
    except re.error:
        return re.search(re.escape(expr), text, flags=re.IGNORECASE) is not None


def matching_choices(rule: dict, event_info: EventInfo) -> list[Choice]:
    """Filter choices according to a rule's text criteria.

    ``question``, ``choices``, and ``consequences`` are optional pattern fields.
    Patterns within one field are alternatives; configured fields must all
    match, while missing or empty fields add no restriction. Invalid regular
    expressions are matched literally by ``_match_regex``.

    A rule without choice, consequence, or custom logic is ignored so a
    question-only rule cannot select every choice. If a custom callback is
    configured without choice or consequence patterns, pass it every choice
    that passes the question filter.
    """
    question = rule.get("question")
    choices, consequences = rule.get("choices"), rule.get("consequences")
    if question and not _match_regex(event_info.question, question):
        return []
    if not (choices or consequences or rule.get("custom")):
        return []
    return [choice for choice in event_info.choices
            if (not choices or _match_regex(choice.text, choices))
            and (not consequences or _match_regex(choice.consequence, consequences))]


def custom_rule(name: str):
    """注册自定义状态判断函数的装饰器"""
    def decorator(func: CustomFunction):
        CUSTOM_RULE_REGISTRY[name] = func
        return func
    return decorator


@custom_rule("sample")
def test_sample(context: Context, rule: dict, event_info: EventInfo, matched_choices: list[Choice]) -> Choice:
    """测试用"""
    return matched_choices[0]
