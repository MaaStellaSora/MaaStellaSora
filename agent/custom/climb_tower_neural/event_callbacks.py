            restored, _ = self.runtime.note_decisions.prepare_decision_inventory(
                context, reading.image, "event", payment_visible=reading.note_payment_visible)
            if not restored:
                self.runtime.stop_model(context, "event_model_inputs_unconfirmed", phase="event", missing=("note_inventory",))
            return restored and not context.tasker.stopping
            result = analyze_model_event(context, self.runtime, reading, event_id=event_id, page_key=reading.page_key)
        self.runtime.note_decisions.before_event(context,
            event_id=selection["event_id"] if selection else None, event_choice_record_id=choice_record_id,
            choice=decision.text, consequence=decision.consequence, note_effect=detail.get("note_effect"),
            model_event_id=detail.get("event"), option_id=detail.get("option"),
            floor=detail.get("floor"), floor_confirmed=detail.get("floor_confirmed", False),
            floor_candidates=detail.get("floor_candidates", ()))
            self.runtime.notes.confirm_event_choice(event_id=decision.event_id,
                result_after_click=transition == "note_confirm")
