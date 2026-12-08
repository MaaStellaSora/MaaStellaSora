"""Run-scoped note accounting from inventory snapshots, without Maa or OCR calls.

An interval close returns inventory evidence for the inference and research projections.
Completeness follows the page's display rules. In-run inventory bars contain
the selected tower's nine notes; supply and settlement have their own scope.
"""
from copy import deepcopy
from dataclasses import replace

from .note_catalog import MELODIES, melodies_by_id
from .note_inventory import NoteInventory, complete_in_scope
from .note_event_boundary import event_scope, matches_event_result
from .note_boundary import AcceptedNoteResult, NoteBoundaryOutcome, NoteBoundaryRead, NoteMenuBoundary
from .note_interval import (UNRECORDED, ClosedNoteInterval, NoteBattle, NoteEventChoice, NoteInterval,
                            NoteInventoryLink, NotePurchaseCheckout, NoteRunOrigin, NoteSource,
                            ObservedNoteInventory, OpenedNoteInventory, StartedNoteInterval,
                            UpdatedNoteBaseline, compare_interval, event_sources,
                            last_event_click_revision)


NATURAL_REWARD_OBSERVATION = "stable_natural_reward_observation"


class NoteLedger:
    """Keep one initial baseline, fresh snapshots and one pending source.

    ``tower`` is the selected Chinese tower name; ``observe`` consumes the
    ``counts`` observation produced by the inventory readers.
    A partial observation replaces the whole current snapshot, including its
    unknown components. Source IDs, rather than page identities, deduplicate
    battle and operation results.
    """

    def __init__(self, *, latest_read=None):
        self.inventory = NoteInventory(latest_read=latest_read)
        self.run_id = None
        self._started = False
        self._pending = None
        self._closed = set()
        self.closed_battle_count = 0
        self.reward_closed = False
        self._accepted_result = None

    @property
    def started(self):
        return self._started

    @property
    def revision(self):
        return self.inventory.revision

    @property
    def visible_melodies(self):
        return self.inventory.visible_melodies

    def initial_inventory(self):
        return self.inventory.initial_inventory()

    def opening_inventory_scope(self):
        return (*self.visible_melodies, *self.inventory.unresolved_spend_extras())

    def stage_inventory(self, observation, *, opening_page=None, attempt=None):
        if opening_page is not None:
            self.inventory.cache_spend_extras(observation, page=opening_page)
        self.inventory.stage_read(observation, attempt=attempt)

    def decision_counts(self, *, carry_last_displayed=False):
        return self.inventory.decision_counts(carry_last_displayed=carry_last_displayed)

    def purchase_counts(self):
        return self.inventory.purchase_counts()

    def inventory_scope_status(self):
        snapshot = self.inventory.snapshot
        return snapshot["complete"], list(snapshot["scope_melodies"])

    def gains_on_result(self, observation):
        current = self.inventory.snapshot
        # Only a confirmed gain can reopen a completed source after a result.
        return (observation.get("complete") and current["complete"]
            and all(observation["counts"].get(key) is not None and observation["counts"][key] >= current["counts"][key]
                    for key in self.visible_melodies)
            and any(observation["counts"][key] > current["counts"][key] for key in self.visible_melodies))

    def opens_battle_on_result(self, observation):
        return (self.has_pending_source("buy", only=True)
                or self.pending_source is None and (self.gains_on_result(observation) or not self.reward_closed))

    def missing_spend_scope(self):
        scope = self.spend_scope()
        known = self.decision_counts()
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

    def pending_floor(self):
        if self.pending_source == "combined_interval":
            return dict(floor=None, floor_complete=False, floor_source="combined_interval_spans_sources")
        if self._pending is None:
            return dict(floor=None, floor_complete=False, floor_source=None)
        source = self._pending.sources[0]
        return dict(floor=source.floor, floor_complete=bool(source.floor_complete), floor_source=source.floor_source)

    def pending_battle_count(self):
        pending = self._pending
        return sum(source.kind == "battle" for source in pending.sources) if pending else 0

    def locate_pending_battle(self, floor, floor_source):
        pending = self._pending
        if pending and pending.source_type == "battle" and pending.sources[0].floor is None:
            source = pending.sources[0]
            source.reported_floor = floor
            source.floor_complete = floor is not None
            source.floor_source = floor_source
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
        scope = tuple(pending.required_scope or self.visible_melodies)
        return NoteBoundaryRead(scope, page, pending.operation_id, "battle_reward")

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

    def prepare_menu_boundary(self, kind):
        if self._pending is None or self.defer_decision_inventory(kind):
            return NoteMenuBoundary(None, read_menu_inventory=True)
        if kind == "potential" and self._event_preserves_notes():
            return NoteMenuBoundary(None, read_menu_inventory=False)
        if self.pending_source in {"event", "combined_interval"}:
            page = "stable_event_potential" if kind == "potential" else "stable_event_menu_before_decision"
            outcome = self.event_inventory_boundary(page, close_interval=True)
            return NoteMenuBoundary(outcome, read_menu_inventory=kind == "event")
        outcome = self.finish_pending(reason="before_" + kind + "_decision", direct_boundary=True)
        return NoteMenuBoundary(outcome, read_menu_inventory=True)

    def _current_event(self):
        return next(iter(reversed(event_sources(self._pending))), None)

    def close_before_event(self, event_id):
        """Finish a prior source if this menu supplies its inventory boundary."""
        source = self._current_event()
        if source is not None and source.key == ("event", str(event_id)):
            return None
        if self.pending_source in {"event", "combined_interval"}:
            clicked = source.click_revision if source is not None else None
            if clicked is not None and self.observed_in_scope(
                    event_scope(self._pending, self.visible_melodies), page="event", after_revision=clicked) is not None:
                return self.finish_pending(reason="next_event_menu_observation")
            return None
        return self.finish_pending(reason="event_menu_before_click")

    def begin_event(self, operation_id, selection: NoteEventChoice, *, floor=UNRECORDED, **metadata):
        """Keep the current menu identity until the next event is observed."""
        self.reward_closed = False
        incoming = NoteSource(operation_id, selection, reported_floor=floor, **metadata)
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
                        self.observed_in_scope(self.visible_melodies, after_revision=clicked))
            purpose = "event_payment"
        else:
            scope = event_scope(pending, self.visible_melodies)
            snapshot = self.observed_in_scope(scope, after_revision=clicked if clicked is not None else pending.start_revision)
            purpose = "event_reward"
        if snapshot is not None:
            return self.close_event_inventory(close_interval and snapshot["complete"])
        if page == "stable_battle_reward" and pending.required_scope:
            return None
        return NoteBoundaryRead(tuple(scope), page, pending.operation_id, purpose, close_interval)

    def close_event_inventory(self, close):
        if close:
            return self.finish_pending(reason="stable_event_reward_observation", reward=True)

    def prepare_event_payment(self):
        rows = []
        pending = self._pending
        if pending.combined and self.observed_in_scope(event_scope(pending, self.visible_melodies),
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
            source.confirm_event_click(self.revision,
                result_after_click=result_after_click and self.pending_source == "event")
            if source.spends_notes:
                self.invalidate_spend_extras()

    def finish_reward(self):
        self.reward_closed = True

    def reset_reward(self):
        self.reward_closed = False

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
                scope = event_scope(pending, self.visible_melodies)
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
        return self.inventory.current_observation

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
        return self._event("note_source_baseline_updated", source_type=pending["source_type"],
            operation_id=pending["operation_id"], before=deepcopy(before["counts"]),
            before_sources=deepcopy(before["sources"]),
            before_carried_sources=deepcopy(before.get("carried_sources", {})),
            before_revision=before["revision"], before_observed_at=before["observed_at"],
            scope_melodies=list(scope), complete=self.complete_in_scope(before, scope))
        return UpdatedNoteBaseline(self._run_origin(), pending.source_type, pending.operation_id,
            deepcopy(before), tuple(scope), complete_in_scope(before, scope), carried_spend_evidence=True)

    def invalidate_spend_extras(self):
        """Expire earlier extra readings only after a confirmed spend click."""
        self.inventory.invalidate_spend_extras()
        if self._pending is not None:
    def _event(self, event_type, **payload):
        row = dict(event_type=event_type, tower=self.tower,
                   active_melodies=list(self.active_melodies),
                   tracked_melodies=list(self.tracked_melodies))
        if self.run_id is not None:
            row["run_id"] = self.run_id
        row.update(payload)
        return row
        return self._event("note_run_started", **metadata, supply=deepcopy(self.supply),
                           initial=deepcopy(self.initial), initial_sources=deepcopy(self.initial_sources),
                           scope_melodies=list(self.tracked_melodies),
                           complete=bool(complete), missing=missing, conflicts=conflicts, inventory_revision=0)
            self._pending.spend_baseline_locked = True

    def _run_origin(self):
        return NoteRunOrigin(self.inventory.tower, self.inventory.active_melodies,
                             self.inventory.tracked_melodies, self.run_id)

    def begin_run(self, supply, tower, *, run_id=None):
        repeated = self._started and (run_id is None or run_id == self.run_id)
        if not repeated:
            self.__init__(latest_read=self.inventory.latest_read)
            self.run_id = run_id
            self.inventory.begin(supply, tower)
            self._started = True
        return OpenedNoteInventory(self._run_origin(), self.inventory.snapshot, self.inventory.supply, repeated)

    def begin_battle(self, battle_id, *, floor=UNRECORDED, opening_included=None, natural=False, **metadata):
        self.reward_closed = False
        source = NoteSource(battle_id, NoteBattle(opening_included), reported_floor=floor, **metadata)
        if natural and self.pending_source in {"event", "combined_interval"}:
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
        return StartedNoteInterval(deepcopy(self._pending), self.inventory.tower,
            self.inventory.active_melodies, self.inventory.tracked_melodies, self.run_id)

    def require_scope(self, scope):
        if self._pending is not None:
            pending = self._pending
            pending.required_scope = list(dict.fromkeys((
                *(pending.required_scope or pending.before["scope_melodies"]), *scope)))

    def refresh_pending_baseline(self):
        """Replace the event baseline after a detail read, before its click."""
        if (self._pending is None or self._pending.spend_baseline_locked
                or self._pending.source_type == "combined_interval"):
            return None
        self._pending.before = deepcopy(self.inventory.snapshot)
        self._pending.start_revision = self.inventory.revision
        self._pending.spend_original_complete = None
        snapshot = self._pending.before
        return UpdatedNoteBaseline(self._run_origin(), self._pending.source_type, self._pending.operation_id,
            snapshot, tuple(snapshot["scope_melodies"]), snapshot["complete"])

    def begin_purchase(self, operation_id, before_count, *, note_id, quantity, slot,
                       floor=UNRECORDED, **metadata):
        checkout = NotePurchaseCheckout(note_id, quantity, slot, before_count, self.revision)
        return self._begin_source(NoteSource(operation_id, checkout, reported_floor=floor, **metadata))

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
                purchase_operation=None, attempt=None):
        """Replace current counts; prompt pages never create their own delta."""
        links = {}
        if self._pending:
            links = {key: self._pending[key] for key in ("source_type", "operation_id")}
            if self._pending["metadata"].get("independently_observed") is False:
                metadata = self._pending["metadata"]
                links.update({key: metadata[key] for key in ("independently_observed", "analysis_eligible",
                    "probability_eligible", "analysis_exclusion_reason", "opening_included") if key in metadata})
            if source_id is not None and str(source_id) != str(self._pending["operation_id"]):
                self._pending["mixed"] = True
                self._pending["issues"].append("observation_source_mismatch")
        row = self._event("note_inventory_observed", **links, counts=deepcopy(self.current),
                          sources=deepcopy(snapshot["sources"]), complete=snapshot["complete"],
                          scope_melodies=list(snapshot["scope_melodies"]),
                          missing=list(snapshot["missing"]), incomplete=list(snapshot["incomplete"]),
                          conflicts=list(snapshot["conflicts"]), page=snapshot["page"],
                          observed_at=snapshot["observed_at"], inventory_revision=self.revision,
                          observation=deepcopy(observation))
        if source_id is not None:
            row["observed_source_id"] = source_id
        if self._gap_before is not None:
            row["unattributed_interval"] = dict(
                status="mixed", complete=False, before=deepcopy(self._gap_before["counts"]),
                after=deepcopy(self.current), delta=_difference(self._gap_before["counts"], self.current),
                total=None, sources=deepcopy(self._gap_sources))
            self._gap_before = None
            self._gap_sources = []
        return row
        if event_result:
            self._link_event_result(observation)
        snapshot = self.inventory.observe(observation, page, purchase_operation=purchase_operation,
                                          attempt=attempt)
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

    def finish_pending(self, *, reason="boundary", unchanged_by_rule=False, final=False, reward=False,
                       direct_boundary=False):
        """Compare the shared page scope; never sum unshown types as zero."""
        if self._pending is None:
            return None
        closed = self._eligible_close(self._pending, reason=reason, unchanged_by_rule=unchanged_by_rule, final=final,
                                      direct_boundary=direct_boundary)
        if closed is not None:
            self._commit_close(closed)
            if reward:
                self.finish_reward()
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
        event = latest.split_source()
        self._commit_close(closed)
        return [closed, *self._begin_source(event)]

    def _eligible_close(self, pending, *, reason, unchanged_by_rule=False, final=False, direct_boundary=False):
        # The result page can already be readable before checkout reads the wallet.
        if not final and pending.checkout_pending:
            return None
        row = self._event("note_delta", **pending["metadata"], source_type=pending["source_type"],
                          operation_id=pending["operation_id"], before=deepcopy(before["counts"]),
                          after=deepcopy(after["counts"]), delta=delta,
                          scope_melodies=scope,
                          total=sum(delta[key] for key in scope) if complete else None,
                          complete=complete, status="mixed" if is_mixed else
                          "complete" if complete else "incomplete", missing=missing, incomplete=incomplete,
                          before_missing=before_missing, after_missing=after_missing,
                          before_revision=before["revision"], after_revision=after["revision"],
                          before_observed_at=before["observed_at"], after_observed_at=after["observed_at"],
                          before_observation_complete=before["complete"], after_observation_complete=after["complete"],
                          before_scope_complete=before_complete, after_scope_complete=after_complete,
                          issues=issues, mixed_sources=deepcopy(pending["mixed_sources"]), reason=reason)
        if before.get("carried_sources"):
            row.update(before_sources=deepcopy(before["sources"]),
                       before_carried_sources=deepcopy(before["carried_sources"]))
        before = pending.before
        has_after = self.inventory.revision > pending.start_revision
        required = pending.required_scope or before["scope_melodies"]
        has_boundary = has_after or unchanged_by_rule
        after = self.inventory.snapshot if has_boundary else self.inventory.unknown_snapshot()
        carried = {}
        if has_after and not direct_boundary and pending.source_type == "battle" and pending.sources[0].opening_included:
            after, carried = self.inventory.opening_result_with_supply(before["counts"], required)
        if not final and not unchanged_by_rule and (not has_after or not complete_in_scope(after, required)):
            return None
        return ClosedNoteInterval(interval=pending, after=after, has_after=has_after,
            unchanged_by_rule=unchanged_by_rule, reason=reason, carried=carried,
            tower=self.inventory.tower, active_melodies=self.inventory.active_melodies,
            tracked_melodies=self.inventory.tracked_melodies, run_id=self.run_id,
            change=compare_interval(pending, after, has_after=has_after, unchanged_by_rule=unchanged_by_rule))

    def _commit_close(self, closed):
        pending = closed.interval
        self.closed_battle_count += sum(source.kind == "battle" for source in pending.sources)
        self._closed.add(pending.key)
        self._pending = None
