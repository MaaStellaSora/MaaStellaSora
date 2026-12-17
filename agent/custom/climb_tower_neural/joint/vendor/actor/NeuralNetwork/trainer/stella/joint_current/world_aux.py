"""Visible physical shop goods shared by runtime roots and replay."""
from __future__ import annotations

from dataclasses import dataclass

from ........critic.vendor import stella_sim as sim


def purchase_action(sid, price, *, note_id=None, role=0):
    """Use simulator drink tiers and preserve the physical slot in the key."""
    if note_id is not None:
        return sim.Action("BUY_NOTE", sid + 1, price, note_id, f"05_NOTE_SID_{sid:02d}")
    tier = sim.DRINK_PRICES.index(price) + 1
    return sim.Action("BUY", tier, price, role, f"04_DRINK_SID_{sid:02d}")


def purchase_slot(action):
    """Recover the physical slot written by purchase_action."""
    return action.index - 1 if action.kind == "BUY_NOTE" else int(action.key.rsplit("_", 1)[-1])


@dataclass(frozen=True, slots=True)
class ShopGood:
    sid: int
    type: str
    note_id: int
    quantity: int
    base_price: int
    price: int
    role: int = 0  # drink scope 1=any, 2=main; not a support identity.
    purchased: bool = False
