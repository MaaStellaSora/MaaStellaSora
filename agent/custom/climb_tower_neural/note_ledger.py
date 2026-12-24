"""Run-scoped note accounting from inventory snapshots, without Maa or OCR calls.

An interval close returns inventory evidence for the inference and research projections.
Completeness follows the page's display rules. In-run inventory bars contain
the selected tower's nine notes; supply and settlement have their own scope.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Literal

from .note_catalog import MELODIES, melodies_by_id
from .note_inventory import NoteInventory, complete_in_scope
from .note_interval import (ClosedNoteInterval, NoteBattle, NoteEventChoice, NoteInterval,
                            NoteInventoryLink, NotePurchaseCheckout, NoteRunOrigin, NoteSource,
                            ObservedNoteInventory, OpenedNoteInventory, StartedNoteInterval,
                            UpdatedNoteBaseline, compare_interval, event_sources,
                            last_event_click_revision)


NATURAL_REWARD_OBSERVATION = "stable_natural_reward_observation"
EVENT_REWARD_OBSERVATION = "stable_event_reward_observation"


@dataclass(frozen=True)
class AcceptedNoteResult:
    """A one-use disposition for the immediately following Pipeline action."""

    source: Literal["battle", "event"]
    closes_interval: bool


@dataclass(frozen=True)
class NoteBoundaryRead:
    """The stock a bag visit must supply before the pending source can close."""

    scope: tuple[str, ...]
    page: str
    operation_id: str | int
    purpose: Literal["battle_reward", "event_payment", "event_reward"]
    close_reason: str | None = None


NoteBoundaryOutcome = ClosedNoteInterval | NoteBoundaryRead | None


def matches_event_result(source, scope, before, after):
    """Whether the first stock after a click differs from ``before`` by exactly the event's effect."""
    if after is None or after["revision"] != source.click_revision + 1 or not complete_in_scope(before, scope):
        return False
    changes = {key: after["counts"][key] - before["counts"][key] for key in scope
               if after["counts"][key] != before["counts"][key]}
    effect = source.note_effect
    if effect is None:
        return source.model_event_id is not None and not changes
    direction = -1 if effect.operation == "spend" else 1
    if effect.selection == "specified":
        return changes == {effect.melody: direction * effect.count}
    return all(change * direction > 0 for change in changes.values()) and (
        sum(changes.values()) == direction * effect.count)


class NoteLedger:
    """Keep one initial baseline, fresh snapshots and one pending source.

    ``tower`` is the selected Chinese tower name; ``observe`` consumes the
    ``counts`` observation produced by the inventory readers.
    A partial observation replaces the whole current snapshot, including its
    unknown components. Source IDs, rather than page identities, deduplicate
    battle and operation results.
    """

    def __init__(self):
        self.inventory = NoteInventory()
        self._pending = None
        self._closed = set()
        self.closed_battle_count = 0
        self.reward_closed = False
        self._accepted_result = None

    @property
    def started(self):
        return self.inventory.supply is not None

    def gains_on_result(self, observation):
        current, visible = self.inventory.snapshot, self.inventory.visible_melodies
        # Only a confirmed gain can reopen a completed source after a result.
        return (observation.get("complete") and current["complete"]
            and all(observation["counts"].get(key) is not None and observation["counts"][key] >= current["counts"][key]
                    for key in visible)
            and any(observation["counts"][key] > current["counts"][key] for key in visible))

    def opens_battle_on_result(self, observation):
        return (self.has_pending_source("buy", only=True)
                or self.pending_source is None and (self.gains_on_result(observation) or not self.reward_closed))

    def missing_spend_scope(self):
        scope = self.spend_scope()
        known = self.inventory.decision_counts()
        if (self.inventory.decision_observation().get("complete") and not self.inventory.unresolved_spend_extras()
                and all(known.get(key) is not None for key in scope)):
            return None
        return scope

    @property
    def pending_source(self):
        return self._pending.source_type if self._pending else None

    @property
    def pending_operation_id(self):
        return self._pending.operation_id if self._pending else None

    def has_pending_source(self, kind, *, only=False):
        return bool(self._pending) and (all if only else any)(
            source.kind == kind for source in self._pending.sources)

    def pending_battle_count(self):
        pending = self._pending
        return sum(source.kind == "battle" for source in pending.sources) if pending else 0

    def locate_pending_battle(self, floor, floor_source):
        pending = self._pending
        if pending and pending.source_type == "battle" and pending.sources[0].floor is None:
            source = pending.sources[0]
            source.floor, source.floor_source = floor, floor_source
            return True
        return False

    def battle_inventory_boundary(self, page) -> NoteBoundaryOutcome:
        if not self.has_pending_source("battle"):
            return None
        pending = self._pending
        opening_matches = (page == "stable_battle_reward" and pending.source_type == "battle"
            and pending.sources[0].opening_included and self.inventory.opening_result_matches_staged_read())
        closed = self.finish_pending(reason="opening_inventory_confirmed_by_result" if opening_matches
                                     else NATURAL_REWARD_OBSERVATION, reward=True)
        if closed is not None:
            return closed
        scope = self._read_scope(pending)
        return NoteBoundaryRead(scope, page, pending.operation_id, "battle_reward", NATURAL_REWARD_OBSERVATION)

    def defer_decision_inventory(self, kind):
        pending = self._pending
        return bool(pending and (kind == "potential" and pending.sources[0].opening_included
            or pending.source_type == "event" and pending.sources[0].click_revision is None))

    def _event_preserves_notes(self):
        events = event_sources(self._pending)
        return bool(events) and all(source.model_event_id is not None and source.note_effect is None for source in events)

    def confirm_event_potential_reward(self):
        if self.pending_source == "event" and self._event_preserves_notes():
            return self.finish_pending(reason="confirmed_event_potential_reward", reward=True, unchanged_by_rule=True)

    def prepare_menu_boundary(self, kind) -> tuple[NoteBoundaryOutcome, bool]:
        """Close or request the pending source, and tell whether the menu may read more stock."""
        if self._pending is None or self.defer_decision_inventory(kind):
            return None, True
        page = "stable_event_potential" if kind == "potential" else f"stable_{kind}_menu_before_decision"
        if self.has_pending_source("battle"):
            # A menu still gives us a boundary before the next battle's drops.
            return self.battle_inventory_boundary(page), True
        if kind == "potential" and self._event_preserves_notes():
            return None, False
        if self.pending_source in {"event", "combined_interval"}:
            return self.event_inventory_boundary(page, close_interval=True), kind == "event"
        return self.finish_pending(reason="before_" + kind + "_decision"), True

    def _current_event(self):
        return next(iter(reversed(event_sources(self._pending))), None)

    def close_before_event(self):
        """Finish a purchase or battle completed by this menu; events were settled while preparing it."""
        if self.pending_source not in {"event", "combined_interval"}:
            return self.finish_pending(reason="event_menu_before_click")

    def begin_event(self, operation_id, selection: NoteEventChoice, *, floor=None):
        """Keep the current menu identity until the next event is observed."""
        self.reward_closed = False
        incoming = NoteSource(operation_id, selection, floor)
        source = self._current_event()
        if source is not None and source.key == incoming.key:
            source.select_event(incoming)
            return []
        if self.pending_source in {"event", "combined_interval"}:
            return self.add_source(incoming)
        return self._begin_source(incoming)

    def event_spends_notes(self):
        source = self._current_event()
        return bool(source is not None and source.spends_notes)

    def event_inventory_boundary(self, page, *, close_interval) -> NoteBoundaryOutcome:
        pending = self._pending
        if self.pending_source not in {"event", "combined_interval"}:
            return None
        clicked = last_event_click_revision(event_sources(pending))
        if page == "stable_event_menu":
            scope = self.spend_scope()
            snapshot = (None if self.inventory.unresolved_spend_extras() else
                        self.observed_in_scope(self.inventory.visible_melodies, after_revision=clicked))
            purpose = "event_payment"
        else:
            scope = self._read_scope(pending)
            snapshot = self.observed_in_scope(scope, after_revision=clicked if clicked is not None else pending.start_revision)
            purpose = "event_reward"
        reason = EVENT_REWARD_OBSERVATION if close_interval else None
        if snapshot is not None:
            return self.finish_pending(reason=reason, reward=True) if close_interval else None
        if page == "stable_battle_reward" and pending.required_scope:
            return None
        return NoteBoundaryRead(tuple(scope), page, pending.operation_id, purpose, reason)

    def prepare_event_payment(self):
        rows = []
        pending = self._pending
        if pending.combined and self.observed_in_scope(self._read_scope(pending),
                after_revision=last_event_click_revision(event_sources(pending))):
            rows.extend(self.separate_unclicked_event())
        if self.inventory.revision > self._pending.start_revision:
            refreshed = self.refresh_pending_baseline()
            if refreshed is not None:
                rows.append(refreshed)
        enriched = self.prepare_spend_baseline()
        if enriched is not None:
            rows.append(enriched)
        return rows

    def confirm_event_choice(self, *, event_id=None, result_after_click=False):
        source = (self._current_event() if event_id is None else next((source for source in
            event_sources(self._pending) if source.key == ("event", str(event_id))), None))
        if source is not None:
            source.confirm_event_click(self.inventory.revision,
                result_after_click=result_after_click and self.pending_source == "event")
            if source.spends_notes:
                # A random spend can draw off-tower stock, so earlier readings of it expire.
                self.inventory.invalidate_spend_extras()
                self._pending.spend_baseline_locked = True

    def record_result(self, *, observed):
        self._accepted_result = self._result_boundary() if observed else None

    def take_result(self):
        result, self._accepted_result = self._accepted_result, None
        return result

    def _result_boundary(self):
        if self.has_pending_source("battle"):
            return AcceptedNoteResult("battle", closes_interval=True)
        if self.pending_source == "combined_interval":
            return AcceptedNoteResult("event", closes_interval=True)
        if self.pending_source == "event":
            pending = self._pending
            source = pending.sources[0]
            if source.result_after_click:
                scope = self._read_scope(pending)
                after = self.observed_in_scope(scope, page="result", after_revision=source.click_revision)
                return AcceptedNoteResult("event", matches_event_result(source, scope, pending.before, after))
            return AcceptedNoteResult("event", closes_interval=False)
        return None

    def observed_in_scope(self, scope, *, after_revision=None, page=None):
        """Return a complete reading for this boundary, never one before an unobserved change."""
        current = self.inventory.snapshot
        if ((after_revision is not None and self.inventory.revision <= after_revision)
                or (page is not None and current["page"] != page) or not complete_in_scope(current, scope)):
            return None
        return current

    def spend_scope(self):
        """The nine tower types and extras that may participate in this spend."""
        extras = self.inventory.possible_spend_extras()
        pending = self._pending
        if pending:
            extras.update(key for key, count in pending.before["counts"].items()
                          if key not in self.inventory.visible_melodies and count is not None and count > 0)
            if pending.spend_baseline_locked or pending.source_type == "combined_interval":
                extras.update(pending.required_scope or ())
        return self.inventory.visible_melodies + tuple(key for key in MELODIES
                                            if key not in self.inventory.visible_melodies and key in extras)

    def prepare_spend_baseline(self):
        """Enrich a pre-click baseline with still valid, evidenced extra stock.

        The inventory observation stays unchanged. Once a spend has clicked,
        or sources have merged, later reads cannot replace its first baseline.
        """
        pending = self._pending
        if pending is None:
            return None
        before = pending.before
        previous = (dict(before["counts"]), list(before["scope_melodies"]),
                    before["complete"], pending.required_scope)
        scope = self.spend_scope()
        pending.required_scope = list(scope)
        frozen = pending.spend_baseline_locked or pending.source_type == "combined_interval"
        if not frozen:
            if pending.spend_original_complete is None:
                pending.spend_original_complete = complete_in_scope(before, self.inventory.visible_melodies)
            blocked = set(before["conflicts"] + before["incomplete"])
            for melody in scope:
                cached = self.inventory.known_spend_observation(melody)
                if (melody in self.inventory.visible_melodies or melody in blocked or before["counts"][melody] is not None
                        or not cached or not cached["valid"] or cached["count"] <= 0):
                    continue
                before["counts"][melody] = cached["count"]
                before["sources"][melody] = "carried_from_" + cached["page"]
                before.setdefault("carried_sources", {})[melody] = deepcopy(cached)
            before["scope_melodies"] = list(dict.fromkeys((*before["scope_melodies"], *scope)))
            before["missing"] = [key for key in before["scope_melodies"] if before["counts"][key] is None]
            before["complete"] = bool(pending.spend_original_complete and not (
                before["missing"] or before["incomplete"] or before["conflicts"]))
        if previous == (before["counts"], before["scope_melodies"], before["complete"], pending.required_scope):
            return None
        return UpdatedNoteBaseline(self._run_origin(), pending.source_type, pending.operation_id,
            deepcopy(before), tuple(scope), complete_in_scope(before, scope), carried_spend_evidence=True)

    def _run_origin(self):
        return NoteRunOrigin(self.inventory.tower, self.inventory.active_melodies,
                             self.inventory.tracked_melodies)

    def begin_run(self, supply, tower):
        self.inventory.begin(supply, tower)
        return OpenedNoteInventory(self._run_origin(), self.inventory.snapshot, self.inventory.supply)

    def begin_battle(self, battle_id, *, floor=None, floor_source=None, source_basis=None,
                     opening_included=False, natural=False):
        self.reward_closed = False
        source = NoteSource(battle_id, NoteBattle(opening_included), floor, floor_source, source_basis)
        if natural and self.pending_source in {"event", "combined_interval"}:
            # An unmatched result may already include this battle. Only a previous
            # stable menu can still supply a separate pre-battle observation.
            last_click = last_event_click_revision(event_sources(self._pending))
            if (self.inventory.snapshot["page"] == "result"
                    or last_click is not None and self.inventory.revision <= last_click):
                return self.add_source(source)
        return self._begin_source(source)

    def add_source(self, source):
        pending = self._pending
        if pending is None or not pending.add(source):
            return []
        if source.kind == "battle":
            # The earlier observation still belongs to the preceding source.
            pending.start_revision = self.inventory.revision
        return [self._source_started()]

    def _source_started(self):
        return StartedNoteInterval(self._run_origin(), deepcopy(self._pending))

    def _interval_scope(self, pending):
        """The same comparison scope drives bag requests, closing and the recorded delta."""
        specified = (event.note_effect.melody for event in event_sources(pending)
                     if event.note_effect and event.note_effect.melody)
        return tuple(dict.fromkeys((*self.inventory.visible_melodies,
            *(pending.required_scope or pending.before["scope_melodies"]), *specified)))

    def _unchanged_extras(self, pending):
        # Random spending can draw from off-tower stock. A confirmed spend expires
        # previous evidence even when a later observation happens to match it.
        if pending.spend_baseline_locked or any(event.spends_notes for event in event_sources(pending)):
            return {}
        changed = {event.note_effect.melody for event in event_sources(pending) if event.note_effect}
        changed.update(melodies_by_id()[source.purchase.note_id] for source in pending.sources if source.purchase)
        return {key: value for key, value in self.inventory.known_spend_extras().items()
                if key not in changed and pending.before["counts"][key] == value}

    def _read_scope(self, pending):
        unchanged = self._unchanged_extras(pending)
        return tuple(key for key in self._interval_scope(pending) if key not in unchanged)

    def refresh_pending_baseline(self):
        """Replace the event baseline after a detail read, before its click."""
        if (self._pending is None or self._pending.spend_baseline_locked
                or self._pending.source_type == "combined_interval"):
            return None
        # Only the working baseline may be enriched with carried stock before publication.
        snapshot = self.inventory.snapshot
        self._pending.before = deepcopy(snapshot)
        self._pending.start_revision = self.inventory.revision
        self._pending.spend_original_complete = None
        return UpdatedNoteBaseline(self._run_origin(), self._pending.source_type, self._pending.operation_id,
            snapshot, tuple(snapshot["scope_melodies"]), snapshot["complete"])

    def begin_purchase(self, operation_id, before_count, *, note_id, quantity, slot, floor=None):
        checkout = NotePurchaseCheckout(note_id, quantity, slot, before_count, self.inventory.revision)
        return self._begin_source(NoteSource(operation_id, checkout, floor))

    def _purchase_source(self, operation_id):
        if self._pending is None:
            return None
        for source in self._pending.sources:
            if source.purchase is not None and str(source.operation_id) == str(operation_id):
                return source
        return None

    def purchase_inventory_matches(self, operation_id):
        source = self._purchase_source(operation_id)
        if source is None:
            return False
        checkout = source.purchase
        melody = melodies_by_id()[checkout.note_id]
        observed = self.inventory.purchase_result_count(melody, operation_id, after_revision=checkout.start_revision)
        return observed == checkout.before_count + checkout.quantity

    def record_purchase_debit(self, operation_id, *, confirmed):
        source = self._purchase_source(operation_id)
        if source is not None:
            source.operation = replace(source.purchase, debit_confirmed=confirmed)

    def _begin_source(self, source):
        if source.key in self._closed or (self._pending and self._pending.key == source.key):
            return []
        rows = []
        previous = self.finish_pending(reason="next_source")
        if self._pending is not None:
            return self.add_source(source)
        if previous is not None:
            rows.append(previous)
        before = deepcopy(self.inventory.snapshot)
        self._pending = NoteInterval([source], before, self.inventory.revision)
        rows.append(self._source_started())
        return rows

    def observe(self, observation, *, page=None, event_result=False,
                purchase_operation=None, failure=None):
        """Replace current counts; prompt pages never create their own delta."""
        if event_result:
            self._link_event_result(observation)
        snapshot = self.inventory.observe(observation, page, purchase_operation=purchase_operation,
                                          failure=failure)
        pending = self._pending
        return ObservedNoteInventory(self._run_origin(), snapshot, self.pending_source,
                                     self.pending_operation_id, deepcopy(pending.sources[0]) if pending else None)

    def _link_event_result(self, observation):
        before = self._pending.before
        after_scope = observation["scope_melodies"]
        link = NoteInventoryLink(tuple(before["scope_melodies"]), tuple(after_scope),
            tuple(key for key in after_scope if before["counts"][key] is None))
        if self._pending.combined:
            self._pending.inventory_link = link
        else:
            self._pending.sources[0].inventory_link = link

    def finish_pending(self, *, reason="boundary", unchanged_by_rule=False, final=False, reward=False):
        """Compare the source interval, leaving unobserved changes unknown."""
        if self._pending is None:
            return None
        closed = self._eligible_close(self._pending, reason=reason, unchanged_by_rule=unchanged_by_rule, final=final)
        if closed is not None:
            self._commit_close(closed)
            if reward:
                self.reward_closed = True
        return closed

    def separate_unclicked_event(self):
        """Close a candidate prefix before replacing the active interval."""
        pending = self._pending
        if pending is None or not pending.combined:
            return []
        latest = pending.sources[-1]
        if latest.kind != "event" or latest.click_revision is not None:
            return []
        closed = self._eligible_close(pending.without_tail(), reason="next_event_menu_observation")
        if closed is None:
            return []
        self._commit_close(closed)
        return [closed, *self._begin_source(latest)]

    def _eligible_close(self, pending, *, reason, unchanged_by_rule=False, final=False):
        # The result page can already be readable before checkout reads the wallet.
        if not final and pending.checkout_pending:
            return None
        has_after = self.inventory.revision > pending.start_revision
        required = self._interval_scope(pending)
        if has_after:
            after, carried = self.inventory.with_unchanged_extras(self._unchanged_extras(pending))
        else:
            after = self.inventory.snapshot if unchanged_by_rule else self.inventory.unknown_snapshot()
            carried = {}
        if not final and not unchanged_by_rule and (not has_after or not complete_in_scope(after, required)):
            return None
        return ClosedNoteInterval(self._run_origin(), interval=pending, after=after, has_after=has_after,
            unchanged_by_rule=unchanged_by_rule, reason=reason, carried=carried,
            change=compare_interval(pending, after, required, has_after=has_after, unchanged_by_rule=unchanged_by_rule))

    def _commit_close(self, closed):
        pending = closed.interval
        self.closed_battle_count += sum(source.kind == "battle" for source in pending.sources)
        self._closed.add(pending.key)
        self._pending = None
