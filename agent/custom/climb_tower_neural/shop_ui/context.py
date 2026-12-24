"""Per-visit neural data; the native shop's configuration tables are read-only."""
from dataclasses import dataclass, field

from custom.climb_tower.climb_tower_shop.context import ShopParams


@dataclass(slots=True)
class Item:
    grid_num: int = 0
    internal_name: str = ""
    quantity: int = 0
    price: int = 0
    display_name: str = ""
    trekker_specified: bool = False
    missing: list[str] = field(default_factory=list)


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
    _item_reverse_maps: dict[str, str] = field(init=False, repr=False)

    @classmethod
    def from_node(cls, context, node_name):
        """Read the native shop settings attached to the entry node."""
        return cls(ShopParams(**(context.get_node_data(node_name) or {}).get("attach", {})))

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
