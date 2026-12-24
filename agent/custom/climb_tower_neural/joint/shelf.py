"""Project one observed UI shelf for both decisions and joint inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..critic.vendor import stella_sim as sim
from ..note_catalog import has_purchase_capacity, melodies_by_id, note_ids
from ..shop_ui.price import standard_price
from .history import JointObservationIncomplete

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
    base_price: int
    price: int
    role: int = 0  # drink scope 1=any, 2=main; not a support identity.
    purchased: bool = False


@dataclass(frozen=True, slots=True)
class ShelfProjection:
    goods: tuple[ShopGood, ...]
    incomplete: str | None

    def joint_goods(self):
        if self.incomplete is not None:
            raise JointObservationIncomplete(self.incomplete)
        return self.goods


def project_shelf(items: tuple[ShelfEntry, ...]):
    goods = []
    incomplete = None
    ids = note_ids()
    for item in sorted(items, key=lambda row: row.grid_num):
        name = item.internal_name
        drink = name == "potential_drink"
        quantity = 1 if drink else item.quantity
        note_id = 0 if drink else ids.get(name)
        if item.missing:
            incomplete = incomplete or "货架缺少已确认的名称、数量或价格"
        elif not drink and quantity not in (5, 15):
            incomplete = incomplete or f"音符商品数量未映射：{quantity}"
        if not drink and (note_id is None or quantity not in (5, 15)):
            continue
        goods.append(ShopGood(
            sid=item.grid_num - 1, type="drink" if drink else "note", note_id=note_id,
            quantity=quantity, base_price=standard_price(name, quantity),
            price=item.price, role=(2 if item.trekker_specified else 1) if drink else 0,
            purchased=item.bought))
    return ShelfProjection(tuple(goods), incomplete)


@dataclass(frozen=True)
class PreparedShop:
    """The accepted shop menu; actions keep their physical shelf slots."""
    state: sim.PublicState
    actions: tuple[sim.Action, ...]
    shelf: ShelfView
    projection: ShelfProjection

    def purchase_item(self, action: sim.Action):
        return self.shelf.item(purchase_slot(action) + 1)


def prepare_shop(state, candidates, shelf: ShelfView, purchase_inventory, *, enhancement_cost) -> PreparedShop:
    projection = project_shelf(shelf.items)
    items = {good.sid + 1: good for good in projection.goods}
    stock = [list(row) for row in sim.EMPTY_STOCK]
    for good in items.values():
        if good.type == "drink" and not good.purchased:
            stock[good.role - 1][sim.DRINK_PRICES.index(good.price)] += 1
    melodies = melodies_by_id()
    actions = []
    for candidate in candidates:
        if candidate.kind != "BUY":
            actions.append(candidate)
            continue
        good = items.get(candidate.index)
        if good is None or good.purchased:
            continue
        if good.type == "drink":
            action = purchase_action(good.sid, good.price, role=good.role)
        else:
            count = purchase_inventory.get(melodies[good.note_id])
            if count is None or not has_purchase_capacity(count):
                continue
            action = purchase_action(good.sid, good.price, note_id=good.note_id)
        actions.append(action)
    core = replace(state, phase="SHOP", stock=tuple(map(tuple, stock)), firstInitial=False,
        freeEnhance=enhancement_cost == 0, paidIndex=sim.PRICES.index(enhancement_cost) if enhancement_cost else 0)
    return PreparedShop(core, tuple(actions), shelf, projection)
