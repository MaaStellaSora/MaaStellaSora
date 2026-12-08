"""Per-visit neural data; the native shop's configuration tables are read-only."""
from dataclasses import dataclass, field

from custom.climb_tower.climb_tower_shop.context import (
    ITEM_STANDARD_PRICES, Item as NativeItem, ShopParams,
)


@dataclass
class Item(NativeItem):
    missing: list[str] = field(default_factory=list)


class ShelfCompleteness:
    missing: tuple[str, ...]
    potential_missing: tuple[str, ...]
    has_readable_goods: bool

    @property
    def fields_complete(self) -> bool:
        return not self.missing

    @classmethod
    def inspect(cls, items, params):
        by_slot = {item.grid_num: item for item in items}
        missing = tuple(f"shop_slot_{slot}_{field}"
                        for slot in range(1, len(params.item_rois) + 1)
                        for field in (by_slot[slot].missing if slot in by_slot else ("unread",)))
        potential_missing = tuple(f"shop_slot_{item.grid_num}_{field}" for item in items
                                  if item.internal_name == "potential_drink" for field in item.missing)
        readable = any(not item.missing and item.internal_name in params.item_translations
                       and item.quantity > 0 and item.price > 0 for item in items)
        return cls(missing, potential_missing, readable)
@dataclass(slots=True)
class ShopContext:
    params: ShopParams
    shop_type: str = ""
    current_coin: int = -1
    refresh_remaining: int = -1
    refresh_remaining_observed: int = -1
    refresh_remaining_basis: str = "unconfirmed"
    refresh_cost: int = -1
    current_enhancement_cost: int = -1
    estimated_enhancement_cost: int | None = None
    items: list[Item] = field(default_factory=list)
    _item_reverse_maps: dict[str, str] = field(init=False, repr=False)

    def __post_init__(self):
        self._item_reverse_maps = {
            name: internal_name
            for internal_name, languages in self.params.item_translations.items()
            for name in languages.get(self.params.lang, ())
        }

    def parse_item_name(self, text):
        if text in self._item_reverse_maps:
            return self._item_reverse_maps[text]
        for name, internal_name in self._item_reverse_maps.items():
            if name in text:
                return internal_name
        return ""

    @property
