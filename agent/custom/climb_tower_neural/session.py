"""Observed run facts shared by callbacks, independent of research recording."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import threading
import uuid

from .shop_ui.context import ShelfCompleteness, ShelfEntry, ShopParams
    from .shop_ui.context import Item

LINK_FIELDS = {"operation_id", "origin_operation_id", "offer_id", "reward_chain_id",
               "stock_scan_id", "shop_visit_id", "event_id", "source_type"}


@dataclass(frozen=True)
class ShelfView:
    items: tuple[ShelfEntry, ...]
    generation: int
    generation_id: str | None
    cause: str
    shop_visit_id: str | None
    type_counts: dict[str, int]
    completeness: ShelfCompleteness

    def item(self, grid_num: int) -> ShelfEntry:
        return next(item for item in self.items if item.grid_num == grid_num)

class RunSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.run_confirmed = False
            self.current_floor_observation = None
            self.last_confirmed_floor = None
            self.current_wallet_observation = None
            self._operations = []
            self._purchase_wallets = {}
            self.shelf_generation = 0
            self.shelf_generation_id = None
            self.shelf_cause = ""
            self.shop_visit_id = None
            self._shelf_items: tuple[ShelfEntry, ...] = ()
            self._shelf_completeness = ShelfCompleteness.inspect((), ShopParams)
            self.shelf_type_counts = Counter()
            self._shelf_slot_types = {}
            self._purchased_slots = set()

    def begin_run(self):
        """A real tower screen has confirmed the pending start click."""
        self.reset()
        self.run_confirmed = True

    def observe_floor(self, page, observation):
        """Keep this read, including unknowns, separately from the last clear HUD.

        A hidden plaque is not a new exact floor observation. Its previous
        confirmed value can still bound the route after a reward page closes.
        Recording IDs and write success do not determine either fact.
        """
        current = dict(deepcopy(observation), page=page)
        self.current_floor_observation = current
        if current.get("complete") and current.get("source") == "floor_hud" and current.get("floor") is not None:
            self.last_confirmed_floor = current
        return current
    def observe_event_menu(self, page_key, choices, menu_identity=None):
            identity = ((menu_identity[0], frozenset(menu_identity[1])) if menu_identity else None)
            same_occurrence = bool(current and not current["clicked"] and (
                current["signature"] == signature if identity is None else current["identity"] == identity))
            repeated = same_occurrence and current["signature"] == signature
            if not same_occurrence:
            current.update(question=question, choices=menu, signature=signature, identity=identity)
            return dict(event_id=current["event_id"], repeated=repeated, reobserved=same_occurrence and not repeated,
                        question=question, choices=observed)
    def observe_shelf(self, items: list[Item], *, shop_visit_id, params=ShopParams, refreshed=False):
        """Publish one actual shelf; scans never manufacture a generation."""
        with self.lock:
            if shop_visit_id != self.shop_visit_id or refreshed:
                self.shelf_generation += 1
                self.shelf_generation_id = uuid.uuid4().hex
                self.shelf_cause = "RESTOCK" if refreshed else "INITIAL"
                self.shop_visit_id = shop_visit_id
                self._shelf_slot_types = {}
                self._purchased_slots.clear()
            self._shelf_items = tuple(ShelfEntry.from_item(item, self.shelf_generation_id) for item in items)
            self._shelf_completeness = ShelfCompleteness.inspect(self._shelf_items, params)
            # A physical slot contributes once per generation, even when its
            # quantity/price is unread or scoring falls back to the pure actor.
            for item in self._shelf_items:
                name = item.internal_name
                if not name or "name" in item.missing:
                    continue
                slot = item.grid_num
                previous = self._shelf_slot_types.get(slot)
                if previous == name:
                    continue
                if previous is not None:
                    self.shelf_type_counts[previous] -= 1
                    if not self.shelf_type_counts[previous]:
                        del self.shelf_type_counts[previous]
                self.shelf_type_counts[name] += 1
                self._shelf_slot_types[slot] = name
            return self.shelf_generation_id

    def close_shelf(self):
        """Discard current goods on departure, retaining observed type evidence."""
        with self.lock:
            self._shelf_items = ()
            self._shelf_completeness = ShelfCompleteness.inspect((), ShopParams)

    def mark_shelf_purchased(self, item: ShelfEntry):
        """Commit the purchase against its physical slot in the observed generation."""
        with self.lock:
            if item.generation_id == self.shelf_generation_id:
                self._purchased_slots.add(item.grid_num)

    def purchased_slots(self, shop_visit_id: str) -> frozenset[int]:
        with self.lock:
            return frozenset(self._purchased_slots) if shop_visit_id == self.shop_visit_id else frozenset()

    def shelf_generation_for(self, shop_visit_id: str) -> str | None:
        with self.lock:
            return self.shelf_generation_id if self.shop_visit_id == shop_visit_id else None

    def shelf_snapshot(self) -> ShelfView:
        with self.lock:
            items = tuple(replace(item, bought=True) if item.grid_num in self._purchased_slots else item
                          for item in self._shelf_items)
            return ShelfView(items, self.shelf_generation, self.shelf_generation_id, self.shelf_cause,
                             self.shop_visit_id, dict(self.shelf_type_counts), self._shelf_completeness)

    @property
    def current_action_links(self):
        with self.lock:
            links = dict(self._operations[-1]) if self._operations else {}
            links.setdefault("operation_id", None)
            return links

    @contextmanager
    def action_scope(self, **links):
        # Nested Maa run_task callbacks can execute on another Python thread.
        links = {key: value for key, value in links.items() if key in LINK_FIELDS}
        with self.lock:
            operations = self._operations
            operations.append(links)
        try:
            yield
        finally:
            with self.lock:
                operations.remove(links)

    @contextmanager
    def purchase_wallet_capture(self, operation_id):
        with self.lock:
            evidence = dict(before_wallet=deepcopy(self.current_wallet_observation), wallets=[])
            captures = self._purchase_wallets
            captures[operation_id] = evidence
        try:
            yield evidence
        finally:
            with self.lock:
                captures.pop(operation_id)

    def observe_wallet(self, reading):
        """Accept one completed UI reading, including missing or conflicting amounts."""
        with self.lock:
            current = deepcopy(reading)
            current.update(self.current_action_links)
            current["observation_id"] = uuid.uuid4().hex
            self.current_wallet_observation = current
            purchase = self._purchase_wallets.get(current["operation_id"])
            if purchase is not None:
                purchase["wallets"].append(current)
            return current
