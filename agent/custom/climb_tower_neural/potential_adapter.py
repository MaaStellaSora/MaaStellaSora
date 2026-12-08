"""Core potential selection and confirmed drink inventory."""
from dataclasses import replace

from .critic.vendor import stella_sim as sim


def available_potential_actions(state, candidates):
    visible = {(action.kind, action.index, action.price) for action in candidates}
    return tuple(action for action in sim.legal_actions(state)
                 if (action.kind, action.index, action.price) in visible)


def consume_drink_stock(state, *, price, trekker_specified):
    """Project one confirmed drink purchase onto the model's stock."""
    drink_type = 2 if trekker_specified else 1
    price_index = sim.DRINK_PRICES.index(price)
    stock = [list(row) for row in state.stock]
    if stock[drink_type - 1][price_index] < 1:
        raise ValueError("已确认饮品奖励没有对应的在售库存")
    stock[drink_type - 1][price_index] -= 1
    return replace(state, stock=tuple(map(tuple, stock)))


def prepare_core(candidates, decision_context):
    cards = {row["ui_index"]: row for row in decision_context["visible_cards"]}
    return max(candidates, key=lambda action: cards[action.index]["target_level"] > 0)
