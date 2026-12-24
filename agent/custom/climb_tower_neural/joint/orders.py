"""Evaluate note baskets on hypothetical shelves. Only exits commit the basket."""
from dataclasses import replace
from itertools import combinations

import numpy as np

from ..note_catalog import NOTE_PURCHASE_LIMIT
from .note_rules import NOTE_INDEX, highest_concerto_levels, load_rules
from .shelf import purchase_action, purchase_slot


def _baskets(root, goods):
    """Affordable baskets in stable cost order, omitting dominated purchases."""
    stock = np.asarray([count or 0 for count in root.notes])
    needs, levels, _ = load_rules().concerto_requirements(root.setup)
    demand = needs.max((0, 1))
    notes = np.asarray([NOTE_INDEX[g.note_id] for g in goods])
    adds = np.zeros((len(goods), len(stock)), dtype=int)
    adds[np.arange(len(goods)), notes] = [g.quantity for g in goods]
    masks = np.array([[i in chosen for i in range(len(goods))]
                      for size in range(len(goods) + 1) for chosen in combinations(range(len(goods)), size)])
    cost = masks @ np.asarray([g.price for g in goods])
    # Two slots may sell the same note. Test demand just before each purchase.
    before = stock[notes] + masks @ np.triu(adds[:, notes], 1)
    legal = (~masks | (before < np.minimum(demand[notes], NOTE_PURCHASE_LIMIT))).all(1)
    indices = np.flatnonzero(legal & (cost <= root.core.coins))
    indices = indices[np.argsort(cost[indices], kind="stable")]
    after = stock + masks[indices] @ adds
    totals = highest_concerto_levels(after, needs, levels).sum(-1)
    final = root.core.shopReturnPhase == "END" and not root.core.restocks
    worth = totals[:, None] if final else np.minimum(after, demand)
    prices = cost[indices]
    dominates = (prices[:, None] <= prices) & (worth[:, None] >= worth).all(-1)
    # Keep the first of equal baskets. The empty basket is scored by the caller.
    beaten = (dominates & ~(dominates.T & np.tri(len(indices), dtype=bool))).any(0)
    for i in np.flatnonzero(~beaten)[1:]:
        basket = tuple(g for g, buy in zip(goods, masks[indices[i]]) if buy)
        counts = tuple(int(new) if old is not None else None for old, new in zip(root.notes, after[i]))
        yield basket, int(prices[i]), counts, int(totals[i] - totals[0])


def order_menus(roots, actions, weight):
    """Keep BUY_NOTE in each input menu, including the unmodified first menu."""
    yield roots, actions, (), 0
    root = roots[0][0]
    slots = {purchase_slot(a) for a in actions if a.kind == "BUY_NOTE"}
    source = root.core.source
    reward = source is not None and source.returnPhase == "SHOP" and any(a.kind == "REROLL" for a in actions)
    if weight <= 0 or not (slots or reward):
        return
    goods = tuple(g for g in root.full_stock
                  if g.type == "note" and not g.purchased and (reward or g.sid in slots)
                  and g.price <= root.core.coins and root.notes[NOTE_INDEX[g.note_id]] is not None)
    if not goods:
        return
    for basket, cost, counts, gain in _baskets(root, goods):
        purchases = tuple(purchase_action(g.sid, g.price, note_id=g.note_id) for g in basket)
        coins = root.core.coins - cost
        shelf = tuple(replace(g, purchased=True) if g in basket else g for g in root.full_stock)
        menu = tuple(a for a in actions if a.price <= coins and (a.kind != "BUY_NOTE" or
                     (a not in purchases and counts[NOTE_INDEX[a.type]] < NOTE_PURCHASE_LIMIT)))
        after = tuple((replace(r, core=replace(r.core, coins=coins), notes=counts, full_stock=shelf), belief, mass)
                      for r, belief, mass in roots)
        yield after, menu, purchases, gain
