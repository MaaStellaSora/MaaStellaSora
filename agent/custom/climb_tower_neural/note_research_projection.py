"""Turn inventory facts into the existing research records."""
from copy import deepcopy

from .critic.rules import BATTLE_ROUTE
from .note_interval import (UNRECORDED, ClosedNoteInterval, ObservedNoteInventory, OpenedNoteInventory,
                            StartedNoteInterval, UpdatedNoteBaseline, event_sources, last_event_click_revision)


COMBINED_OBSERVATION = "stable_page_combined_observation"
_SOURCE_REWARDED_BOUNDARIES = {
    "next_event_menu_observation", "stable_natural_reward_observation", "stable_event_reward_observation",
}


def combined_interval_basis(kinds):
    kinds = tuple(kinds)
    if all(kind == "event" for kind in kinds):
        return "consecutive_events_without_intermediate_capture"
    if kinds[-1] == "battle" and all(kind == "event" for kind in kinds[:-1]):
        return "event_then_battle_without_intermediate_capture"
    return "sources_without_intermediate_capture"


def effect_fields(effect):
    fields = dict(operation=effect.operation, selection=effect.selection)
    if effect.target is not UNRECORDED:
        fields["melody"] = effect.target
    fields["count"] = effect.count
    if effect.weights is not None:
        fields["probability"] = list(effect.weights)
    return fields


def inventory_link_fields(link):
    return (dict(before_scope_melodies=list(link.before_scope), after_scope_melodies=list(link.after_scope),
                 unobserved_before_melodies=list(link.unread_before)) if link is not None else {})


def source_fields(source):
    fields = {}
    if source.reported_floor is not UNRECORDED:
        fields["floor"] = source.floor
    for key, value in (
        ("floor_complete", source.floor_complete), ("floor_source", source.floor_source),
        ("source_basis", source.source_basis),
        ("opening_included", source.opening_included), ("independently_observed", source.independently_observed),
        ("analysis_eligible", source.analysis_eligible), ("probability_eligible", source.probability_eligible),
    ):
        if value is not None:
            fields[key] = value
    if source.analysis_exclusion_reason is not UNRECORDED:
        fields["analysis_exclusion_reason"] = source.analysis_exclusion_reason
    event = source.event
    if event is not None:
        if event.floor_candidates is not None:
            fields["event_floor_candidates"] = list(event.floor_candidates)
        if event.choice is not None:
            fields["choice"] = event.choice
        if event.consequence is not None:
            fields["consequence"] = event.consequence
        if event.effect is not UNRECORDED:
            fields["note_effect"] = effect_fields(event.effect) if event.effect is not None else None
        if event.spends_notes is not None:
            fields["spends_notes"] = event.spends_notes
        for key, value in (("event_choice_record_id", event.event_choice_record_id),
                           ("model_event_id", event.reported_event_id), ("option_id", event.option_id)):
            if value is not UNRECORDED:
                fields[key] = value
        if source.event_unconfirmed:
            fields.update(analysis_eligible=False, probability_eligible=False,
                          analysis_exclusion_reason="event_click_unconfirmed")
        else:
            fields["event_click_inventory_revision"] = event.click.revision
            if event.click.result_after_click is not None:
                fields["event_result_after_click"] = event.click.result_after_click
    checkout = source.purchase
    if checkout is not None:
        fields.update(note_id=checkout.note_id, quantity=checkout.quantity, slot=checkout.slot)
    fields.update(inventory_link_fields(source.inventory_link))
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
    first = source_fields(pending.sources[0])
    if not pending.combined:
        return first
    summary = {key: value for key, value in first.items() if key not in (
        "choice", "consequence", "note_effect", "spends_notes", "model_event_id", "option_id",
        "event_choice_record_id", "event_floor_candidates", "event_click_inventory_revision", "event_result_after_click")}
    summary.update(floor=None, floor_complete=False, floor_source="combined_interval_spans_sources",
        independently_observed=False, analysis_eligible=False, probability_eligible=False,
        analysis_exclusion_reason="combined_sources_not_separable")
    summary.update(inventory_link_fields(pending.inventory_link))
    basis = combined_interval_basis(source.kind for source in pending.sources)
    events = event_sources(pending)
    result = dict(summary, interval_basis=basis,
        event_components=[component_record(pending, event) for event in events],
        event_floor_candidates=sorted({floor for event in events
                                       for floor in event.event.floor_candidates or ()}))
    clicked = last_event_click_revision(events)
    if clicked is not None:
        result["event_click_inventory_revision"] = clicked
    if "event_result_after_click" in first:
        result["event_result_after_click"] = first["event_result_after_click"]
    return result


def interval_record(event, facts):
    row = dict(event_type=event, tower=facts.tower, active_melodies=list(facts.active_melodies),
               tracked_melodies=list(facts.tracked_melodies))
    if facts.run_id is not None:
        row["run_id"] = facts.run_id
    return row


def started_interval_record(started):
    pending = started.interval
    before = pending.before
    row = interval_record("note_source_started", started)
    if pending.combined:
        row.update(source_metadata(pending), **pending.reference(), mixed_sources=included_sources(pending),
            before=deepcopy(before["counts"]), before_revision=before["revision"],
            scope_melodies=list(before["scope_melodies"]), complete=before["complete"], status="combined")
    else:
        row.update(source_metadata(pending), **pending.reference(), before=deepcopy(before["counts"]),
            before_revision=before["revision"], before_page=before["page"], before_observed_at=before["observed_at"],
            complete=before["complete"], scope_melodies=list(before["scope_melodies"]), missing=list(before["missing"]),
            status="complete" if before["complete"] else "incomplete")
    return row


def closed_interval_record(closed):
    pending, after, change = closed.interval, closed.after, closed.change
    before = pending.before
    reason = closed.reason
    row = interval_record("note_delta", closed)
    row.update(source_metadata(pending), **pending.reference(),
        before=deepcopy(before["counts"]), after=deepcopy(after["counts"]), delta=dict(change.delta),
        scope_melodies=list(change.scope), total=change.total, complete=change.complete,
        status="complete" if change.complete else "incomplete",
        missing=list(change.missing), incomplete=list(change.incomplete),
        before_missing=list(change.before_missing), after_missing=list(change.after_missing),
        before_revision=before["revision"], after_revision=after["revision"],
        before_observed_at=before["observed_at"], after_observed_at=after["observed_at"],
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
    if opened.already_open:
        row = interval_record("note_run_start_repeated", opened.origin)
        row.update(reason="run_already_started", counts=deepcopy(snapshot["counts"]),
                   inventory_revision=snapshot["revision"])
        return row
    row = interval_record("note_run_started", opened.origin)
    row.update(supply=deepcopy(opened.supply), initial=deepcopy(snapshot["counts"]),
        initial_sources=deepcopy(snapshot["sources"]), scope_melodies=list(opened.origin.tracked_melodies),
        complete=snapshot["complete"], missing=list(snapshot["missing"]), conflicts=list(snapshot["conflicts"]),
        inventory_revision=snapshot["revision"])
    return row


def baseline_record(updated):
    snapshot = updated.snapshot
    row = interval_record("note_source_baseline_updated", updated.origin)
    row.update(source_type=updated.source_type, operation_id=updated.operation_id, before=deepcopy(snapshot["counts"]))
    if updated.carried_spend_evidence:
        row.update(before_sources=deepcopy(snapshot["sources"]),
                   before_carried_sources=deepcopy(snapshot.get("carried_sources", {})))
    row["before_revision"] = snapshot["revision"]
    if updated.carried_spend_evidence:
        row["before_observed_at"] = snapshot["observed_at"]
    row.update(scope_melodies=list(updated.required_scope), complete=updated.complete)
    return row


def inventory_record(observed):
    snapshot, source = observed.snapshot, observed.source
    row = interval_record("note_inventory_observed", observed.origin)
    if source is not None:
        row.update(source_type=observed.source_type, operation_id=observed.operation_id)
        if observed.source_type == "combined_interval":
            row.update(independently_observed=False, analysis_eligible=False, probability_eligible=False,
                       analysis_exclusion_reason="combined_sources_not_separable")
        elif source.independently_observed is False:
            row["independently_observed"] = False
            if source.analysis_eligible is not None:
                row["analysis_eligible"] = source.analysis_eligible
            if source.probability_eligible is not None:
                row["probability_eligible"] = source.probability_eligible
            if source.analysis_exclusion_reason is not UNRECORDED:
                row["analysis_exclusion_reason"] = source.analysis_exclusion_reason
        if row.get("independently_observed") is False and source.opening_included is not None:
            row["opening_included"] = source.opening_included
    row.update(counts=deepcopy(snapshot["counts"]), sources=deepcopy(snapshot["sources"]),
        complete=snapshot["complete"], scope_melodies=list(snapshot["scope_melodies"]),
        missing=list(snapshot["missing"]), incomplete=list(snapshot["incomplete"]), conflicts=list(snapshot["conflicts"]),
        page=snapshot["page"], observed_at=snapshot["observed_at"], inventory_revision=snapshot["revision"],
        observation=deepcopy(snapshot["observation"]))
    return row


_LEDGER_RECORDS = {
    ClosedNoteInterval: closed_interval_record,
    StartedNoteInterval: started_interval_record,
    OpenedNoteInventory: opened_inventory_record,
    UpdatedNoteBaseline: baseline_record,
    ObservedNoteInventory: inventory_record,
}


def note_record_payload(facts, **observed_fields):
    payload = _LEDGER_RECORDS[type(facts)](facts)
    event = payload.pop("event_type")
    payload.update(observed_fields)
    if event in {"note_delta", "note_inventory_observed"}:
        payload["probability_eligible"] = (bool(payload.get("complete", False))
            and payload.get("floor") is not None and payload.get("floor_complete", True)
            and payload.get("independently_observed", True) and payload.get("analysis_eligible", True))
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
        fields = dict(phase=request.phase, operation_id=request.operation_id, page=request.page,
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
