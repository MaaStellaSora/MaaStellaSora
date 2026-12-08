"""Project one observed UI shelf for both decisions and joint inputs."""
from dataclasses import dataclass

from ..note_catalog import note_ids
from ..shop_ui.context import ITEM_STANDARD_PRICES, ShelfEntry
from ..shop_ui.price import price_key
from .history import JointObservationIncomplete
from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.world_aux import ShopGood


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
            quantity=quantity, base_price=ITEM_STANDARD_PRICES[price_key(name, quantity)],
            price=item.price, role=(2 if item.trekker_specified else 1) if drink else 0,
            purchased=item.bought))
    return ShelfProjection(tuple(goods), incomplete)
