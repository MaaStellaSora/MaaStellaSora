"""Offer each potential action once and pair shop exits with affordable baskets."""
from itertools import combinations

import numpy as np

from ..note_catalog import NOTE_PURCHASE_LIMIT
from ._features import SWAPS, settled, setup as concerto_setup
from .note_rules import NOTE_INDEX, load_rules
from .shelf import purchase_action, purchase_slot


def _baskets(root, goods):
    """Affordable baskets in stable cost order, omitting dominated purchases."""
    stock = np.asarray([count or 0 for count in root.notes])
    setup = concerto_setup(load_rules().concerto_layout(root.setup).tobytes())
    notes = np.asarray([NOTE_INDEX[g.note_id] for g in goods])
    adds = np.zeros((len(goods), len(stock)), dtype=int)
    adds[np.arange(len(goods)), notes] = [g.quantity for g in goods]
    masks = np.array([[i in chosen for i in range(len(goods))]
                      for size in range(len(goods) + 1) for chosen in combinations(range(len(goods)), size)])
    cost = masks @ np.asarray([g.price for g in goods])
    # Two slots may sell the same note. Test the inventory limit just before each purchase.
    before = stock[notes] + masks @ np.triu(adds[:, notes], 1)
    legal = (~masks | (before < NOTE_PURCHASE_LIMIT)).all(1)
    indices = np.flatnonzero(legal & (cost <= root.core.coins))
    indices = indices[np.argsort(cost[indices], kind="stable")]
    after = stock + masks[indices] @ adds
    final = root.core.shopReturnPhase == "END" and not root.core.restocks
    if final:
        # A basket may also be worth it for the exchanges that it spares.
        levels, exchanged = settled(after.T.astype(np.int16), setup)
        worth = np.column_stack((levels.sum(0), -exchanged))
    else:
        # Surplus of any type may be exchanged at settlement.
        surplus = np.maximum(after - setup.most, 0).sum(1)
        worth = np.column_stack((np.minimum(after, setup.most), np.minimum(surplus, SWAPS)))
    prices = cost[indices]
    dominates = (prices[:, None] <= prices) & (worth[:, None] >= worth).all(-1)
    # Keep the first of equal baskets. The empty basket is already in the menu.
    beaten = (dominates & ~(dominates.T & np.tri(len(indices), dtype=bool))).any(0)
    for i in np.flatnonzero(~beaten)[1:]:
        purchases = tuple(purchase_action(g.sid, g.price, note_id=g.note_id)
                          for g, buy in zip(goods, masks[indices[i]]) if buy)
        yield purchases, root.core.coins - prices[i]


def action_plans(root, actions, weight):
    """Only restocking or leaving pays for notes. Other actions keep the shelf for the next decision."""
    for action in actions:
        if action.kind != "BUY_NOTE":
            yield action, ()
    exits = [action for action in actions if action.kind in ("RESTOCK", "LEAVE")]
    if weight <= 0 or not exits:
        return
    slots = {purchase_slot(action) for action in actions if action.kind == "BUY_NOTE"}
    goods = tuple(g for g in root.full_stock if g.sid in slots)
    if goods:
        for purchases, left in _baskets(root, goods):
            for action in exits:
                if action.price <= left:
                    yield action, purchases
