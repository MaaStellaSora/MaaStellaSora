"""Turn inventory facts into the existing research records."""
from copy import deepcopy
from dataclasses import asdict

from .critic.rules import BATTLE_ROUTE
from .note_interval import (ClosedNoteInterval, ObservedNoteInventory, OpenedNoteInventory,
                            StartedNoteInterval, UpdatedNoteBaseline, event_sources, last_event_click_revision)


COMBINED_OBSERVATION = "stable_page_combined_observation"
_SOURCE_REWARDED_BOUNDARIES = {
    "next_event_menu_observation", "stable_natural_reward_observation", "stable_event_reward_observation",
}
_BAR_PAGES = {"event", "result", "settlement"}
# An action owns the route position confirmed at its click. A battle records what located it.
_ACTION_FLOOR_SOURCES = {"event": "confirmed_event_action_route", "buy": "confirmed_shop_action_route"}
_INELIGIBLE = dict(independently_observed=False, analysis_eligible=False, probability_eligible=False)
_OPENING = dict(_INELIGIBLE, opening_included=True, analysis_exclusion_reason="opening_and_first_battle_not_separable")
_COMBINED = dict(_INELIGIBLE, analysis_exclusion_reason="combined_sources_not_separable")
_COMBINED_FLOOR = dict(floor=None, floor_complete=False, floor_source="combined_interval_spans_sources")


def combined_interval_basis(kinds):
    kinds = tuple(kinds)
    if all(kind == "event" for kind in kinds):
        return "consecutive_events_without_intermediate_capture"
    if kinds[-1] == "battle" and all(kind == "event" for kind in kinds[:-1]):
        return "event_then_battle_without_intermediate_capture"
    return "sources_without_intermediate_capture"


def inventory_link_fields(link):
    return (dict(before_scope_melodies=list(link.before_scope), after_scope_melodies=list(link.after_scope),
                 unobserved_before_melodies=list(link.unread_before)) if link is not None else {})


def floor_fields(source):
    return dict(floor=source.floor, floor_complete=source.floor is not None,
                floor_source=_ACTION_FLOOR_SOURCES.get(source.kind, source.floor_source))


def _shared_fields(source):
    """What a combined interval still inherits from its first source."""
    fields = floor_fields(source)
    if source.source_basis is not None:
        fields["source_basis"] = source.source_basis
    if source.opening_included:
        fields.update(_OPENING)
    if source.purchase is not None:
        fields.update(note_id=source.purchase.note_id, quantity=source.purchase.quantity, slot=source.purchase.slot)
    fields.update(inventory_link_fields(source.inventory_link))
    return fields


def _event_fields(source):
    event, located = source.event, source.floor is not None
    eligible = located and event.click is not None
    fields = dict(choice=event.choice, consequence=event.consequence, option_id=event.option_id,
        note_effect=dict(asdict(event.effect), probability=list(event.effect.probability)) if event.effect else None,
        spends_notes=event.spends_notes, event_choice_record_id=event.event_choice_record_id,
        event_floor_candidates=list(event.floor_candidates),
        independently_observed=True, analysis_eligible=eligible, probability_eligible=eligible,
        analysis_exclusion_reason="event_click_unconfirmed" if event.click is None else
                                  None if located else "source_identity_unconfirmed")
    if event.click is not None:
        fields["event_click_inventory_revision"] = event.click.revision
        if event.click.result_after_click:
            fields["event_result_after_click"] = True
    return fields


def source_fields(source):
    fields = _shared_fields(source)
    if source.event is not None:
        fields.update(_event_fields(source))
    elif source.kind == "battle":
        fields.setdefault("independently_observed", True)
    return fields


def included_sources(pending):
    return [component_record(pending, source) for source in pending.sources] if pending.combined else []


def component_record(pending, source):
    fields = source_fields(source)
    if source.kind == "event":
        fields["source_basis"] = ("event_choice_unconfirmed" if source.event_unconfirmed
                                  else "confirmed_event_choice")
    elif source is pending.sources[0]:
        fields.setdefault("source_basis", "unobserved_source_boundary")
    return dict(fields, **source.reference())


def source_metadata(pending):
    first = pending.sources[0]
    if not pending.combined:
        return source_fields(first)
    events = event_sources(pending)
    fields = dict(_shared_fields(first), **_COMBINED_FLOOR)
    fields.update(_COMBINED, **inventory_link_fields(pending.inventory_link),
        interval_basis=combined_interval_basis(source.kind for source in pending.sources),
        event_components=[component_record(pending, event) for event in events],
        event_floor_candidates=sorted({floor for event in events for floor in event.event.floor_candidates}))
    clicked = last_event_click_revision(events)
    if clicked is not None:
        fields["event_click_inventory_revision"] = clicked
    if first.result_after_click:
        fields["event_result_after_click"] = True
    return fields


def origin_fields(origin):
    return dict(tower=origin.tower, active_melodies=list(origin.active_melodies),
                tracked_melodies=list(origin.tracked_melodies))


def started_interval_record(started):
    pending = started.interval
    before = pending.before
    row = dict(source_metadata(pending), **pending.reference(), before=deepcopy(before["counts"]),
               before_revision=before["revision"], scope_melodies=list(before["scope_melodies"]),
               complete=before["complete"])
    if pending.combined:
        row.update(mixed_sources=included_sources(pending), status="combined")
    else:
        row.update(before_page=before["page"], missing=list(before["missing"]),
                   status="complete" if before["complete"] else "incomplete")
    return row


def closed_interval_record(closed):
    pending, after, change = closed.interval, closed.after, closed.change
    before = pending.before
    reason = closed.reason
    row = dict(source_metadata(pending), **pending.reference(),
        before=deepcopy(before["counts"]), after=deepcopy(after["counts"]), delta=dict(change.delta),
        scope_melodies=list(change.scope), total=change.total, complete=change.complete,
        status="complete" if change.complete else "incomplete",
        missing=list(change.missing), incomplete=list(change.incomplete),
        before_missing=list(change.before_missing), after_missing=list(change.after_missing),
        before_revision=before["revision"], after_revision=after["revision"],
        before_observation_complete=before["complete"], after_observation_complete=after["complete"],
        before_scope_complete=change.before_complete, after_scope_complete=change.after_complete,
        issues=list(change.issues), mixed_sources=included_sources(pending), reason=reason)
    if pending.combined:
        # Source-specific reward boundaries have always shared a wire label.
        # For other callers, a complete pair promotes the label and retains the boundary.
        if reason in _SOURCE_REWARDED_BOUNDARIES:
            row["reason"] = COMBINED_OBSERVATION
        elif change.complete and reason != COMBINED_OBSERVATION:
            row.update(reason=COMBINED_OBSERVATION, boundary_reason=reason)
    if before.get("carried_sources"):
        row.update(before_sources=deepcopy(before["sources"]),
                   before_carried_sources=deepcopy(before["carried_sources"]))
    if closed.carried:
        key = "after_carried_from_supply" if before["page"] == "initial_supply" else "after_carried_unchanged"
        row[key] = dict(closed.carried)
    if not pending.purchases_confirmed:
        row.update(analysis_eligible=False, analysis_exclusion_reason="purchase_debit_unconfirmed")
    if closed.unchanged_by_rule and not closed.has_after:
        # The known effect preserves these counts; no new OCR frame or
        # inventory revision is invented for the event's reward page.
        row.update(source_basis="confirmed_event_without_note_change",
            independently_observed=False, analysis_eligible=False,
            probability_eligible=False,
            analysis_exclusion_reason="inventory_preserved_by_event_rule")
    return row


def opened_inventory_record(opened):
    snapshot = opened.snapshot
    return dict(supply=deepcopy(opened.supply), initial=deepcopy(snapshot["counts"]),
        initial_sources=deepcopy(snapshot["sources"]), scope_melodies=list(opened.origin.tracked_melodies),
        complete=snapshot["complete"], missing=list(snapshot["missing"]), conflicts=list(snapshot["conflicts"]),
        inventory_revision=snapshot["revision"])


def baseline_record(updated):
    snapshot = updated.snapshot
    row = dict(source_type=updated.source_type, operation_id=updated.operation_id,
               before=deepcopy(snapshot["counts"]), before_revision=snapshot["revision"],
               scope_melodies=list(updated.required_scope), complete=updated.complete)
    if updated.carried_spend_evidence:
        row.update(before_sources=deepcopy(snapshot["sources"]),
                   before_carried_sources=deepcopy(snapshot.get("carried_sources", {})))
    return row


def inventory_record(observed):
    snapshot, source = observed.snapshot, observed.source
    combined = observed.source_type == "combined_interval"
    row = {}
    if source is not None:
        row.update(source_type=observed.source_type, operation_id=observed.operation_id,
                   **(_OPENING if source.opening_included else {}))
        if combined:
            row.update(_COMBINED)
    if snapshot["page"] in _BAR_PAGES:
        row.update(_COMBINED_FLOOR if combined else floor_fields(source) if source is not None else
                   dict(floor=None, floor_complete=False, floor_source=None))
    row.update(counts=deepcopy(snapshot["counts"]), sources=deepcopy(snapshot["sources"]),
        complete=snapshot["complete"], scope_melodies=list(snapshot["scope_melodies"]),
        missing=list(snapshot["missing"]), incomplete=list(snapshot["incomplete"]), conflicts=list(snapshot["conflicts"]),
        page=snapshot["page"], inventory_revision=snapshot["revision"],
        observation=deepcopy(snapshot["observation"]))
    return row


_LEDGER_RECORDS = {
    ClosedNoteInterval: ("note_delta", closed_interval_record),
    StartedNoteInterval: ("note_source_started", started_interval_record),
    OpenedNoteInventory: ("note_run_started", opened_inventory_record),
    UpdatedNoteBaseline: ("note_source_baseline_updated", baseline_record),
    ObservedNoteInventory: ("note_inventory_observed", inventory_record),
}


def probability_eligible(record):
    """Only a located, complete and separable observation can enter probability estimates."""
    return bool(record.get("complete") and record.get("floor") is not None
                and record.get("independently_observed", True) and record.get("analysis_eligible", True))


def note_record_payload(facts, **observed_fields):
    event, build = _LEDGER_RECORDS[type(facts)]
    payload = dict(origin_fields(facts.origin), **build(facts))
    payload.update(observed_fields)
    if event in {"note_delta", "note_inventory_observed"}:
        payload["probability_eligible"] = probability_eligible(payload)
    return event, payload


class NoteResearchRecords:
    """Publish note evidence and link independently recorded battles to later floors."""

    def __init__(self, collector, logger):
        self.collector = collector
        self.logger = logger
        self.unlocated_battles = {}

    def clear(self):
        self.unlocated_battles.clear()

    def emit(self, event, **fields):
        if self.collector.enabled:
            return self.collector.emit(event, **fields)

    def bag_read(self, request, read, complete):
        fields = dict(phase="before" if request.purpose == "event_payment" else "after", operation_id=request.operation_id, page=request.page,
                      complete=complete, bag_closed=read.restored, inventory_page=read.page)
        if read.navigation_failure:
            fields["pipeline_failure"] = read.navigation_failure
        self.emit("note_bag_inventory_read", **fields)

    def publish(self, facts, closed_battle_count, **observed_fields):
        event, fields = note_record_payload(facts, **observed_fields)
        if self.collector.enabled:
            self.collector.note_observation(event, **fields)
            if (event == "note_delta" and fields["source_type"] == "battle"
                    and fields.get("complete") and fields.get("floor") is None):
                self.unlocated_battles[closed_battle_count] = fields["operation_id"]
        if event == "note_delta":
            self.logger.debug("Note delta: source=%(source)s floor=%(floor)s total=%(total)s status=%(status)s", {
                "source": fields["source_type"], "floor": fields.get("floor", "?"),
                "total": fields.get("total"), "status": fields.get("status"),
            })

    def confirm_battle_route(self, battle_count, closed_battle_count):
        if battle_count != closed_battle_count:
            return
        for ordinal, operation_id in self.unlocated_battles.items():
            self.emit("note_source_floor_confirmed", operation_id=operation_id,
                source_type="battle", floor=BATTLE_ROUTE[ordinal - 1], floor_complete=True,
                floor_source="confirmed_battle_route")
        self.clear()
