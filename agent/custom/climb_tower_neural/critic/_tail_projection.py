"""Public menu features and the exact final-shop gate for the actor residual."""
from __future__ import annotations

import numpy as np

from .features import KINDS, PHASES
from ._projection import hot, part
from .vendor import stella_sim as sim

_QUOTE_PRICES = np.asarray(sorted({0, 40, 100, *sim.PRICES, *sim.DRINK_PRICES,
    *(option[0] for event in sim.EVENT_DATA.values() for option in event[2].values())}), np.float32)


def _without_role(card):
    return np.concatenate((card[..., :2], card[..., 5:], card[..., 2:3]), -1)


def tail_domain(root, max_coins):
    phase, position, returns, source = (part(root, name) for name in ("phase", "position", "return_phase", "source"))
    shop = phase[PHASES.index("SHOP")] == 1
    page = (phase[PHASES.index("PAGE")] == 1) | (phase[PHASES.index("ENHANCE_PAGE")] == 1)
    return (np.rint(position[0] * np.float32(46)) == len(sim.ROUTE) + 1
            and np.rint(position[1] * np.float32(20)) == 20
            and (shop or (page and source[12] == 1))
            and (returns[0] == 1 or returns[2] == 1)
            and np.rint(part(root, "wallet")[0] * np.float32(2000)) <= max_coins)


def _legal_features(rows):
    kind, numbers = part(rows, "action_kind"), part(rows, "action_numbers")
    price = np.rint(numbers[:, 0] * 740)
    quote = (price[:, None] == _QUOTE_PRICES).astype(np.float32)
    quotes = kind.T @ quote / 12
    drink = np.rint(numbers[:, 3] * 2).astype(np.intp)
    drink_type = hot(np.clip(drink - 1, 0, 1), 2) * kind[:, KINDS.index("BUY"), None]
    drinks = drink_type.T @ quote / 12
    options = part(rows, "action_option").sum(0)
    select = kind[:, KINDS.index("SELECT")]
    slot = np.rint(numbers[:, 2] * 9).astype(np.intp) - 1
    offer_support = (hot(np.clip(slot, 0, 2), 3) * select[:, None]).sum(0)
    return np.concatenate((quotes.reshape(-1), drinks.reshape(-1), options, offer_support))


def _action_wallet(rows, projector):
    kind, numbers, wallet = (part(rows, name) for name in ("action_kind", "action_numbers", "wallet"))
    enhance = kind[:, KINDS.index("ENHANCE")] > 0
    buy = kind[:, KINDS.index("BUY")] > 0
    restock = kind[:, KINDS.index("RESTOCK")] > 0
    leave = kind[:, KINDS.index("LEAVE")] > 0
    open_shop = kind[:, KINDS.index("OPEN_SHOP")] > 0
    event = (kind[:, KINDS.index("EVENT_OPTION")] + kind[:, KINDS.index("SKIP_EVENT")]) > 0
    free = wallet[:, 2] > 0
    paid = np.rint(wallet[:, 3] * 6)
    paid = np.where(leave, 0, np.minimum(paid + (enhance & ~free), 6))
    stock = np.rint(wallet[:, 4:10] * 8)
    slot = (np.rint(numbers[:, 3] * 2).astype(np.intp) - 1) * 3 + np.rint(numbers[:, 2] * 9).astype(np.intp) - 1
    stock = (stock - hot(np.clip(slot, 0, 5), 6) * buy[:, None]) * (~(restock | open_shop | leave))[:, None]
    option = part(rows, "action_option").argmax(-1)
    probability, delta = projector.event_probability[option], projector.event_delta[option]
    minimum = np.where(probability == 0, np.float32(np.inf), delta).min(-1)
    maximum = np.where(probability == 0, np.float32(-np.inf), delta).max(-1)
    deterministic = minimum == maximum
    event_coins = wallet[:, 0] * 2000 + (probability * delta).sum(-1)
    coins = np.where(event, np.where(deterministic, event_coins, 0), numbers[:, 1] * 2000)
    return np.concatenate((coins[:, None] / 2000,
        (np.sign(coins) * np.log1p(np.abs(coins)) / 10)[:, None],
        (free & ~enhance)[:, None].astype(np.float32), paid[:, None] / 6, stock / 8,
        (wallet[:, 10] - restock / np.float32(2))[:, None],
        (wallet[:, 11] * ~(restock | open_shop | leave))[:, None],
        (~event | deterministic)[:, None].astype(np.float32),
        (~(restock | open_shop))[:, None].astype(np.float32)), -1)


def tail_features(rows, roles, inventory, projected, projector):
    root = rows[:1]
    source = part(root, "source")
    node = np.rint(part(root, "position")[:, 0] * 46).astype(np.intp)
    legal = _legal_features(rows)[None]
    global_ = np.concatenate(tuple(part(root, name) for name in (
        "event_posterior", "coin_posterior", "phase", "position", "return_phase",
        "wallet", "new_history", "seen_events", "event_id", "event_options",
        "event_history", "objective", "affordability")) + (
        source[:, :8], source[:, 11:], _without_role(part(root, "offers").reshape(1, 3, 31)).reshape(1, -1),
        projector.route_table[node], projector.enhance(inventory, part(root, "event_posterior")), legal), -1)
    _, after, derived, selected, select, _, _ = projected
    local_before = roles[0, selected] * select[:, None]
    action = np.concatenate((part(rows, "action_kind"), part(rows, "action_numbers"),
        _without_role(part(rows, "selected_offer")), part(rows, "action_option"),
        part(rows, "event_expectation"), local_before, after, derived, _action_wallet(rows, projector)), -1)
    return global_.astype(np.float32, copy=False), action.astype(np.float32, copy=False)
