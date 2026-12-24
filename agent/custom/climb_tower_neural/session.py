"""Observed run facts shared by callbacks, independent of research recording."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
import threading
from typing import TYPE_CHECKING
import uuid

from .critic.rules import SHOP_SLOTS

if TYPE_CHECKING:
    from .events import EventDecision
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
    # A uniform refresh preserves the visible goods but changes their identity.
    _generation_id: str | None = field(compare=False, repr=False)

    @property
    def generation_id(self) -> str | None:
        return self._generation_id

    @classmethod
    def from_item(cls, item: Item, generation_id: str | None) -> ShelfEntry:
        return cls(item.grid_num, item.internal_name, item.quantity, item.price,
                   item.display_name, False, item.trekker_specified, tuple(item.missing), generation_id)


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
    generation: int
    generation_id: str | None
    cause: str
    shop_visit_id: str | None
    type_counts: dict[str, int]
    completeness: ShelfCompleteness

    def item(self, grid_num: int) -> ShelfEntry:
        return next(item for item in self.items if item.grid_num == grid_num)


@dataclass(frozen=True, slots=True)
class ConfirmedEventChoice:
    decision: EventDecision
    observation: dict | None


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
            self.shelf_generation = 0
            self.shelf_generation_id = None
            self.shelf_cause = ""
            self.shop_visit_id = None
            self._shelf_items: tuple[ShelfEntry, ...] = ()
            self._shelf_completeness = ShelfCompleteness.inspect(())
            self.shelf_type_counts = Counter()
            self._shelf_slot_types = {}
            self._purchased_slots = set()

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

    def observe_event_menu(self, page_key, choices, menu_identity=None):
        """Correlate observed evidence independently of optional recording."""
        with self.lock:
            if not self.run_confirmed or not choices:
                return None
            question, options = page_key
            menu = [dict(text=text, consequence=consequence, box=list(choice.box),
                         observations=deepcopy(choice.observations))
                    for (text, consequence), choice in zip(options, choices)]
            observed = [dict(ui_index=index, text=choice["text"], consequence=choice["consequence"],
                observations={
                    field: {key: value for key, value in reading.items() if key == "complete"}
                    for field, reading in choice["observations"].items()})
                for index, choice in enumerate(menu)]
            signature = page_key, tuple(choice["observations"] for choice in observed)
            identity = ((menu_identity[0], frozenset(menu_identity[1])) if menu_identity else None)
            current = self._event_occurrence
            same_occurrence = bool(current and not current["clicked"] and (
                current["signature"] == signature if identity is None else current["identity"] == identity))
            repeated = same_occurrence and current["signature"] == signature
            if not same_occurrence:
                current = dict(event_id=uuid.uuid4().hex, clicked=False)
                self._event_occurrence = current
            current.update(question=question, choices=menu, signature=signature, identity=identity)
            return dict(event_id=current["event_id"], repeated=repeated, reobserved=same_occurrence and not repeated,
                        question=question, choices=observed)

    @property
    def event_decision(self):
        with self.lock:
            return self._event_decision

    def cache_event_decision(self, decision):
        with self.lock:
            self._event_decision = decision

    def select_event_choice(self, event_id, box, choice):
        """Keep the selected event's evidence available after its route commits."""
        with self.lock:
            current = self._event_occurrence
            if not self.run_confirmed or current is None or current["event_id"] != event_id:
                return None
            matches = [index for index, option in enumerate(current["choices"]) if option["box"] == box]
            choice = dict(choice, selected_ui_index=matches[0] if matches else None)
            changed = current.get("choice") != choice
            current["choice"] = deepcopy(choice)
            current["selection"] = None
            if len(matches) == 1:
                selected = current["choices"][matches[0]]
                current["selection"] = dict(selected_box=list(box), selected_text=selected["text"],
                                            displayed_consequence=selected["consequence"])
            return dict(event_id=event_id, changed=changed, choice=choice)

    def confirm_event_click(self, decision: EventDecision) -> ConfirmedEventChoice | None:
        """Claim a visible transition once for the staged menu occurrence."""
        with self.lock:
            if self._event_decision is not decision:
                return None
            current = self._event_occurrence
            observation = None
            if decision.event_id is not None:
                if current is None or current["event_id"] != decision.event_id or current["clicked"]:
                    return None
                current["clicked"] = True
                observation = deepcopy(current)
            self._event_decision = None
            return ConfirmedEventChoice(decision, observation)

    def event_snapshot(self):
        with self.lock:
            return deepcopy(self._event_occurrence)

    def observe_shelf(self, items: list[Item], *, shop_visit_id, refreshed=False):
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
            self._shelf_completeness = ShelfCompleteness.inspect(self._shelf_items)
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
            self._shelf_completeness = ShelfCompleteness.inspect(())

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
