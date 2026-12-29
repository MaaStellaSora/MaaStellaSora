"""Project one observed UI shelf for both decisions and joint inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..critic.rules import MAX_POTENTIAL_LEVEL
from ..critic.vendor import stella_sim as sim
from ..note_catalog import has_purchase_capacity, melodies_by_id, note_ids

if TYPE_CHECKING:
    from ..session import ShelfEntry, ShelfView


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
    price: int
    role: int = 0  # drink scope 1=any, 2=main; not a support identity.
    purchased: bool = False


def project_shelf(items: tuple[ShelfEntry, ...]):
    goods = []
    ids = note_ids()
    for item in sorted(items, key=lambda row: row.grid_num):
        name = item.internal_name
        drink = name == "potential_drink"
        quantity = 1 if drink else item.quantity
        note_id = 0 if drink else ids.get(name)
        if item.missing or (not drink and (note_id is None or quantity not in (5, 15))):
            continue
        goods.append(ShopGood(
            sid=item.grid_num - 1, type="drink" if drink else "note", note_id=note_id,
            quantity=quantity, price=item.price, role=(2 if item.trekker_specified else 1) if drink else 0,
            purchased=item.bought))
    return tuple(goods)


@dataclass(frozen=True)
class PreparedShop:
    """The accepted shop menu; actions keep their physical shelf slots."""
    state: sim.PublicState
    actions: tuple[sim.Action, ...]
    shelf: ShelfView
    goods: tuple[ShopGood, ...]

    def purchase_item(self, action: sim.Action):
        return self.shelf.item(purchase_slot(action) + 1)


def prepare_shop(state, shelf: ShelfView, purchase_inventory, *, coins, restocks, refresh_cost,
                 enhancement_cost, unread_note_slots=frozenset()) -> PreparedShop:
    """Project the whole shelf, but offer only actions executable on this visit."""
    goods = project_shelf(shelf.items)
    stock = [list(row) for row in sim.EMPTY_STOCK]
    melodies = melodies_by_id()
    actions = [sim.Action("LEAVE")]
    if enhancement_cost <= coins and any(row[3] < MAX_POTENTIAL_LEVEL for row in state.H):
        actions.append(sim.Action("ENHANCE", price=enhancement_cost))
    if restocks > 0 and 0 < refresh_cost <= coins:
        actions.append(sim.Action("RESTOCK", price=refresh_cost))
    for good in goods:
        if good.purchased:
            continue
        available = 0 < good.price <= coins and good.sid + 1 not in unread_note_slots
        if good.type == "drink":
            # An unaffordable drink still belongs to the model's stock.
            stock[good.role - 1][sim.DRINK_PRICES.index(good.price)] += 1
            if available:
                actions.append(purchase_action(good.sid, good.price, role=good.role))
        elif available:
            count = purchase_inventory.get(melodies[good.note_id])
            if count is not None and has_purchase_capacity(count):
                actions.append(purchase_action(good.sid, good.price, note_id=good.note_id))
    core = replace(state, phase="SHOP", coins=coins, restocks=restocks, source=None, offer=(),
        stock=tuple(map(tuple, stock)), firstInitial=False,
        freeEnhance=enhancement_cost == 0, paidIndex=sim.PRICES.index(enhancement_cost) if enhancement_cost else 0)
    actions.sort(key=lambda a: a.key or sim.action_key(a))
    return PreparedShop(core, tuple(actions), shelf, goods)
