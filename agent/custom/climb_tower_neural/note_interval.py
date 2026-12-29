"""One pending inventory interval and its ordered source operations."""
from dataclasses import dataclass, replace
from typing import ClassVar

from .note_inventory import complete_in_scope, inventory_difference


@dataclass(frozen=True)
class NoteEffect:
    operation: str
    selection: str
    melody: str | None
    count: int
    probability: tuple[int, int]

    @classmethod
    def from_rule(cls, effect):
        return cls(effect["operation"], effect["selection"], effect["melody"], effect["count"],
                   tuple(effect["probability"]))


@dataclass(frozen=True)
class NoteInventoryLink:
    before_scope: tuple[str, ...]
    after_scope: tuple[str, ...]
    unread_before: tuple[str, ...]


@dataclass(frozen=True)
class NoteBattle:
    kind: ClassVar[str] = "battle"
    opening_included: bool = False


@dataclass(frozen=True)
class NotePurchaseCheckout:
    kind: ClassVar[str] = "buy"
    note_id: int
    quantity: int
    slot: int
    before_count: int
    start_revision: int
    debit_confirmed: bool | None = None


@dataclass(frozen=True)
class ConfirmedNoteEventClick:
    revision: int
    result_after_click: bool


@dataclass(frozen=True)
class NoteEventChoice:
    kind: ClassVar[str] = "event"
    choice: str = ""
    consequence: str = ""
    effect: NoteEffect | None = None
    model_event_id: int | None = None
    option_id: int | None = None
    event_choice_record_id: str | None = None
    floor_candidates: tuple[int, ...] = ()
    click: ConfirmedNoteEventClick | None = None

    @property
    def spends_notes(self):
        return self.effect is not None and self.effect.operation == "spend"


@dataclass
class NoteSource:
    operation_id: str | int
    operation: NoteBattle | NoteEventChoice | NotePurchaseCheckout
    floor: int | None = None
    # The evidence that located a battle and the page that revealed it.
    floor_source: str | None = None
    source_basis: str | None = None
    inventory_link: NoteInventoryLink | None = None

    @property
    def kind(self):
        return self.operation.kind

    @property
    def opening_included(self):
        return isinstance(self.operation, NoteBattle) and self.operation.opening_included

    @property
    def event(self):
        return self.operation if isinstance(self.operation, NoteEventChoice) else None

    @property
    def purchase(self):
        return self.operation if isinstance(self.operation, NotePurchaseCheckout) else None

    def select_event(self, selection):
        self.operation = replace(selection.event, floor_candidates=self.event.floor_candidates, click=self.event.click)

    def confirm_event_click(self, revision, *, result_after_click):
        receipt = ConfirmedNoteEventClick(revision, result_after_click or self.result_after_click)
        self.operation = replace(self.event, click=receipt)

    @property
    def key(self):
        return self.kind, str(self.operation_id)

    @property
    def model_event_id(self):
        return self.event.model_event_id if self.event is not None else None

    @property
    def note_effect(self):
        return self.event.effect if self.event is not None else None

    @property
    def spends_notes(self):
        return self.event is not None and self.event.spends_notes

    @property
    def click_revision(self):
        click = self.event.click if self.event is not None else None
        return click.revision if click is not None else None

    @property
    def event_unconfirmed(self):
        return self.event is not None and self.event.click is None

    @property
    def result_after_click(self):
        click = self.event.click if self.event is not None else None
        return click is not None and click.result_after_click

    def reference(self):
        return dict(source_type=self.kind, operation_id=self.operation_id)

    def split_source(self):
        return replace(self, source_basis=None)


@dataclass
class NoteInterval:
    sources: list[NoteSource]
    before: dict
    start_revision: int
    required_scope: list[str] | None = None
    spend_baseline_locked: bool = False
    spend_original_complete: bool | None = None
    inventory_link: NoteInventoryLink | None = None

    @property
    def combined(self):
        return len(self.sources) > 1

    @property
    def purchases_confirmed(self):
        return all(source.purchase is None or source.purchase.debit_confirmed is True for source in self.sources)

    @property
    def checkout_pending(self):
        return any(source.purchase is not None and source.purchase.debit_confirmed is None for source in self.sources)

    @property
    def source_type(self):
        return "combined_interval" if self.combined else self.sources[0].kind

    @property
    def operation_id(self):
        if self.combined:
            return "combined_" + "_".join(str(source.operation_id) for source in self.sources)
        return self.sources[0].operation_id

    @property
    def key(self):
        return self.source_type, str(self.operation_id)

    def reference(self):
        return dict(source_type=self.source_type, operation_id=self.operation_id)

    def add(self, source):
        if any(existing.key == source.key for existing in self.sources):
            return False
        self.sources.append(source)
        return True

    def without_tail(self):
        sources = self.sources[:-1]
        if len(sources) == 1:
            return replace(self, sources=[sources[0].split_source()], inventory_link=None)
        return replace(self, sources=sources)


@dataclass(frozen=True)
class NoteRunOrigin:
    tower: str
    active_melodies: tuple[str, ...]
    tracked_melodies: tuple[str, ...]


@dataclass(frozen=True)
class OpenedNoteInventory:
    origin: NoteRunOrigin
    snapshot: dict
    supply: dict


@dataclass(frozen=True)
class StartedNoteInterval:
    origin: NoteRunOrigin
    interval: NoteInterval


@dataclass(frozen=True)
class UpdatedNoteBaseline:
    origin: NoteRunOrigin
    source_type: str
    operation_id: str | int
    snapshot: dict
    required_scope: tuple[str, ...]
    complete: bool
    carried_spend_evidence: bool = False


@dataclass(frozen=True)
class ObservedNoteInventory:
    origin: NoteRunOrigin
    snapshot: dict
    source_type: str | None
    operation_id: str | int | None
    source: NoteSource | None


@dataclass(frozen=True)
class NoteIntervalChange:
    scope: tuple[str, ...]
    delta: dict[str, int | None]
    before_complete: bool
    after_complete: bool
    complete: bool
    before_missing: tuple[str, ...]
    after_missing: tuple[str, ...]
    missing: tuple[str, ...]
    incomplete: tuple[str, ...]
    issues: tuple[str, ...]
    total: int | None

    @property
    def status(self):
        return "complete" if self.complete else "incomplete"


def compare_interval(pending, after, scope, *, has_after, unchanged_by_rule):
    before = pending.before
    delta = inventory_difference(before["counts"], after["counts"])
    before_missing = tuple(melody for melody in scope if before["counts"][melody] is None)
    after_missing = tuple(melody for melody in scope if after["counts"][melody] is None)
    missing = tuple(melody for melody in scope if delta[melody] is None)
    before_complete = complete_in_scope(before, scope)
    after_complete = complete_in_scope(after, scope)
    events_confirmed = not any(source.event_unconfirmed for source in pending.sources)
    purchases_confirmed = pending.purchases_confirmed
    complete = bool(scope and before_complete and after_complete and not missing
                    and purchases_confirmed and events_confirmed)
    issues = []
    if not purchases_confirmed:
        issues.append("purchase_debit_unconfirmed")
    if not events_confirmed:
        issues.append("event_click_unconfirmed")
    if not before_complete or before_missing:
        issues.append("incomplete_before")
    if not (has_after or unchanged_by_rule):
        issues.append("missing_after")
    elif not after_complete or after_missing:
        issues.append("incomplete_after")
    incomplete = tuple(dict.fromkeys(melody for melody in
        (*before["incomplete"], *after["incomplete"], *missing) if melody in scope))
    return NoteIntervalChange(scope, delta, before_complete, after_complete, complete,
        before_missing, after_missing, missing, incomplete, tuple(issues),
        sum(delta[key] for key in scope) if complete else None)


@dataclass(frozen=True)
class ClosedNoteInterval:
    """A committed sequence and its observed inventory before either projection."""
    origin: NoteRunOrigin
    interval: NoteInterval
    after: dict
    has_after: bool
    unchanged_by_rule: bool
    reason: str
    carried: dict
    change: NoteIntervalChange

    @property
    def source_type(self):
        return self.interval.source_type

    @property
    def operation_id(self):
        return self.interval.operation_id

    @property
    def floor(self):
        return None if self.interval.combined else self.interval.sources[0].floor

    @property
    def before_counts(self):
        return self.interval.before["counts"]

    @property
    def after_counts(self):
        return self.after["counts"]

    @property
    def sources(self):
        return self.interval.sources

    @property
    def history_sources(self):
        """Derive the participating effects from the same observed interval."""
        return (tuple(source for source in self.sources if not source.event_unconfirmed)
                if self.interval.purchases_confirmed else ())


def event_sources(pending):
    return tuple(source for source in pending.sources if source.kind == "event") if pending else ()


def last_event_click_revision(events):
    return next((event.click_revision for event in reversed(events) if event.click_revision is not None), None)
