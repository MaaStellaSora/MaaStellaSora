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
    result_after_click: bool | None
    def event_unconfirmed(self):
        return self.event is not None and self.event.click is None

    @property
    def result_after_click(self):
        click = self.event.click if self.event is not None else None
        return click.result_after_click if click is not None else None
    @property
    def purchases_confirmed(self):
        return all(source.purchase is None or source.purchase.debit_confirmed is True for source in self.sources)

    @property
    def checkout_pending(self):
        return any(source.purchase is not None and source.purchase.debit_confirmed is None for source in self.sources)

    @property
    def source_type(self):
        return "combined_interval" if self.combined else self.sources[0].kind
def compare_interval(pending, after, *, has_after, unchanged_by_rule):
    events_confirmed = not any(source.event_unconfirmed for source in pending.sources)
    purchases_confirmed = pending.purchases_confirmed
    complete = bool(scope and before_complete and after_complete and not missing
                    and purchases_confirmed and events_confirmed)
    issues = []
    if not purchases_confirmed:
        issues.append("purchase_debit_unconfirmed")
    if not events_confirmed:
        issues.append("event_click_unconfirmed")
    if not (has_after or unchanged_by_rule):
    @property
    def history_sources(self):
        """Derive the participating effects from the same observed interval."""
        return (tuple(source for source in self.sources if not source.event_unconfirmed)
                if self.interval.purchases_confirmed else ())
