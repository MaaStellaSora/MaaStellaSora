"""Observed run facts shared by callbacks, independent of research recording."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
import threading
from types import MappingProxyType
from typing import TYPE_CHECKING
import uuid

from .critic.rules import SHOP_SLOTS

if TYPE_CHECKING:
    from .events import EventDecision, EventMenuRead
    from .potential import PotentialRefreshRequest
    from .potential_take import PendingPotentialTake
    from .shop import EnhancementCheckout
    from .shop_drink_purchase import DrinkPurchase
    from .shop_ui.context import Item


LINK_FIELDS = {"operation_id", "offer_id", "reward_chain_id",
               "stock_scan_id", "shop_visit_id", "event_id", "source_type"}


@dataclass(frozen=True, slots=True)
class ShelfEntry:
    grid_num: int
    internal_name: str
    quantity: int
    price: int
    display_name: str
    bought: bool
    trekker_specified: bool
    missing: tuple[str, ...]
    # Keep the generation out of the recorded item and its visible equality.
    _generation_id: str | None = field(compare=False, repr=False)

    @property
    def generation_id(self) -> str | None:
        return self._generation_id

    @classmethod
    def from_item(cls, item: Item, generation_id: str | None, bought: bool) -> ShelfEntry:
        return cls(item.grid_num, item.internal_name, item.quantity, item.price,
                   item.display_name, bought, item.trekker_specified, tuple(item.missing), generation_id)


@dataclass(frozen=True, slots=True)
class ShelfCompleteness:
    missing: tuple[str, ...]
    potential_missing: tuple[str, ...]
    has_readable_goods: bool

    @property
    def fields_complete(self) -> bool:
        return not self.missing

    @classmethod
    def inspect(cls, items):
        by_slot = {item.grid_num: item for item in items}
        missing = tuple(f"shop_slot_{slot}_{field}"
                        for slot in range(1, SHOP_SLOTS + 1)
                        for field in (by_slot[slot].missing if slot in by_slot else ("unread",)))
        potential_missing = tuple(f"shop_slot_{item.grid_num}_{field}" for item in items
                                  if item.internal_name == "potential_drink" for field in item.missing)
        return cls(missing, potential_missing, any(not item.missing for item in items))


@dataclass(frozen=True)
class ShelfView:
    """The goods published for one shelf generation of a shop visit."""
    items: tuple[ShelfEntry, ...]
    generation_id: str | None
    shop_visit_id: str | None
    type_counts: Mapping[str, int]
    completeness: ShelfCompleteness

    def item(self, grid_num: int) -> ShelfEntry:
        return next(item for item in self.items if item.grid_num == grid_num)

    @property
    def purchased_slots(self) -> frozenset[int]:
        return frozenset(item.grid_num for item in self.items if item.bought)


@dataclass(frozen=True, slots=True)
class EventOccurrence:
    """One visit to a menu, independent of its click boxes and research records."""
    event_id: str
    identity: tuple | None
    signature: tuple
    clicked: bool = False


class RunSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.run_id = None
            self.run_confirmed = False
            self.current_wallet_observation = None
            self._verified_reward_wallet = None
            self._operations = []
            self._purchase_wallets = {}
            self.pending_take: PendingPotentialTake | None = None
            self.pending_potential_refresh: PotentialRefreshRequest | None = None
            self.pending_drink_purchase: DrinkPurchase | None = None
            self.pending_enhancement: EnhancementCheckout | None = None
            self.shop_terminal_departure = False
            self._event_occurrence = None
            self._event_decision: EventDecision | None = None
            self._shelf = ShelfView((), None, None, MappingProxyType({}), ShelfCompleteness.inspect(()))
            self._seen_goods = {}

    def prepare_run(self):
        """Allocate identity at the sent start click, before optional recording."""
        with self.lock:
            if self.run_confirmed or self.run_id is None:
                self.reset()
                self.run_id = uuid.uuid4().hex
            return self.run_id

    def begin_run(self):
        """A real tower screen has confirmed the pending start click."""
        with self.lock:
            run_id = self.run_id or uuid.uuid4().hex
            self.reset()
            self.run_id = run_id
            self.run_confirmed = True

    def observe_event_menu(self, reading: EventMenuRead) -> EventOccurrence | None:
        """Correlate observed evidence independently of optional recording."""
        with self.lock:
            if not self.run_confirmed or not reading.choices:
                return None
            signature = reading.page_key, tuple(frozenset((field, row.get("complete"))
                for field, row in choice.observations.items()) for choice in reading.choices)
            identity = None
            if reading.menu is not None:
                event, options = reading.menu.identity
                identity = event, frozenset(options)
            current = self._event_occurrence
            same = current and not current.clicked and (
                current.signature == signature if identity is None else current.identity == identity)
            event_id = current.event_id if same else uuid.uuid4().hex
            self._event_occurrence = EventOccurrence(event_id, identity, signature)
            return self._event_occurrence

    @property
    def event_decision(self):
        with self.lock:
            return self._event_decision

    def cache_event_decision(self, decision):
        with self.lock:
            self._event_decision = decision

    def confirm_event_click(self, decision: EventDecision) -> EventDecision | None:
        """Claim a visible transition once for the staged menu occurrence."""
        with self.lock:
            if self._event_decision is not decision:
                return None
            current = self._event_occurrence
            if decision.event_id is not None:
                if current is None or current.event_id != decision.event_id or current.clicked:
                    return None
                self._event_occurrence = replace(current, clicked=True)
            self._event_decision = None
            return decision

    def event_snapshot(self) -> EventOccurrence | None:
        with self.lock:
            return self._event_occurrence

    def observe_shelf(self, items: list[Item], *, shop_visit_id, refreshed=False):
        """Publish one actual shelf; scans never manufacture a generation."""
        with self.lock:
            new = refreshed or shop_visit_id != self._shelf.shop_visit_id
            generation = uuid.uuid4().hex if new else self._shelf.generation_id
            purchased = frozenset() if new else self._shelf.purchased_slots
            entries = tuple(ShelfEntry.from_item(item, generation, item.grid_num in purchased) for item in items)
            # A slot contributes once per generation, even if only its name is legible.
            for item in entries:
                if item.internal_name and "name" not in item.missing:
                    self._seen_goods[generation, item.grid_num] = item.internal_name
            self._shelf = ShelfView(entries, generation, shop_visit_id,
                MappingProxyType(Counter(self._seen_goods.values())), ShelfCompleteness.inspect(entries))
            return generation

    def mark_shelf_purchased(self, item: ShelfEntry):
        """Commit the purchase against its physical slot in the observed generation."""
        with self.lock:
            shelf = self._shelf
            if item.generation_id == shelf.generation_id:
                items = tuple(replace(entry, bought=True) if entry.grid_num == item.grid_num else entry
                              for entry in shelf.items)
                self._shelf = replace(shelf, items=items)

    def shelf_snapshot(self) -> ShelfView:
        """Last observed shelf, also part of the trained input between stores."""
        with self.lock:
            return self._shelf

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

    def use_reward_wallet(self, wallet):
        """Keep the raw menu read for this receipt, and the verified reward for the next one."""
        with self.lock:
            self._verified_reward_wallet = wallet

    @contextmanager
    def purchase_wallet_capture(self, operation_id):
        with self.lock:
            before = self._verified_reward_wallet or self.current_wallet_observation
            evidence = dict(before_wallet=deepcopy(before), wallets=[], pipeline_wallet=None)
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
            self._verified_reward_wallet = None
            # The last frame includes nested rewards, the debit belongs to its own operation.
            for capture in self._purchase_wallets.values():
                capture["pipeline_wallet"] = current
            purchase = self._purchase_wallets.get(current["operation_id"])
            if purchase is not None:
                purchase["wallets"].append(current)
            return current
