from .critic.rules import BATTLE_ROUTE
def combined_interval_basis(kinds):
    kinds = tuple(kinds)
    if all(kind == "event" for kind in kinds):
        return "consecutive_events_without_intermediate_capture"
    if kinds[-1] == "battle" and all(kind == "event" for kind in kinds[:-1]):
        return "event_then_battle_without_intermediate_capture"
    return "sources_without_intermediate_capture"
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
    if source.kind == "event":
        fields["source_basis"] = ("event_choice_unconfirmed" if source.event_unconfirmed
                                  else "confirmed_event_choice")
        "event_choice_record_id", "event_floor_candidates", "event_click_inventory_revision", "event_result_after_click")}
    if "event_result_after_click" in first:
        result["event_result_after_click"] = first["event_result_after_click"]
        elif change.complete and reason != COMBINED_OBSERVATION:
            row.update(reason=COMBINED_OBSERVATION, boundary_reason=reason)
    if closed.carried:
        row["after_carried_from_supply"] = dict(closed.carried)
    if not pending.purchases_confirmed:
        row.update(analysis_eligible=False, analysis_exclusion_reason="purchase_debit_unconfirmed")
    if closed.unchanged_by_rule and not closed.has_after:
        # The known effect preserves these counts; no new OCR frame or
        # inventory revision is invented for the event's reward page.
        row.update(source_basis="confirmed_event_without_note_change",
            independently_observed=False, analysis_eligible=False,
            probability_eligible=False,
            analysis_exclusion_reason="inventory_preserved_by_event_rule")
        self.unlocated_battles = {}
    def clear(self):
        self.unlocated_battles.clear()
    def publish(self, facts, closed_battle_count, **observed_fields):
            if (event == "note_delta" and fields["source_type"] == "battle"
                    and fields.get("complete") and fields.get("floor") is None):
                self.unlocated_battles[closed_battle_count] = fields["operation_id"]
    def confirm_battle_route(self, battle_count, closed_battle_count):
        if battle_count != closed_battle_count:
            return
        for ordinal, operation_id in self.unlocated_battles.items():
            self.emit("note_source_floor_confirmed", operation_id=operation_id,
                source_type="battle", floor=BATTLE_ROUTE[ordinal - 1], floor_complete=True,
                floor_source="confirmed_battle_route")
        self.clear()
