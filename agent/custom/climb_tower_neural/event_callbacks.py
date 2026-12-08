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
    def _current_choice(self, context, image, cached):
        if classify(context, image, candidates=BAG_RETURN_PAGES | {"settlement"}) != "event":
            return None
        language = self.runtime.language(context)
        question, choices = read_menu_text(context, image, language)
        event, options = cached.menu_identity
        if len(choices) != len(options) or not compatible_questions(cached.page_key[0], question):
            return None
        if len({tuple(choice.box) for choice in choices}) != len(choices):
            return None
        matched = match_event(choices, question=question, language=language)
        if matched is None or matched[0] != event or set(matched[1].values()) != set(options) - {None}:
            return None
        index = next(i for i, option in matched[1].items() if option == options[cached.index])
        return dict(actual_box=list(choices[index].box), selected_ui_index=index,
                    observations=getattr(choices[index], "observations", {}))
        restored, inventory_navigation = self.runtime.note_decisions.prepare_event_inventory(context)
        if inventory_navigation or not restored:
            # A bag visit invalidates the old input frame. Locate the same
            # option again before issuing this event's initial click.
            evidence = read_until(context, lambda ctx, image: self._current_choice(ctx, image, cached))
            if evidence is None:
                return False
            evidence["selection_basis"] = "returned_menu_recognition"
        def check_retry(context, image):
            nonlocal retry_allowed
            retry_allowed = not transition_seen and bool(
                self._current_choice(context, image, cached))
            return marker if retry_allowed else None

        def retry_target(context, image):
            nonlocal retry_allowed, evidence
            if transition_seen or not retry_allowed:
                return None
            retry_allowed = False
            current = self._current_choice(context, image, cached)
            if not current:
                return None
            evidence = dict(current, selection_basis="retry_menu_recognition")
            return evidence["actual_box"]
        confirmed = self.runtime.session.confirm_event_click(cached)
        if confirmed is not None:
            decision = confirmed.decision
            self.runtime.notes.confirm_event_choice(event_id=decision.event_id,
                result_after_click=transition == "note_confirm")
            if self.runtime.tracker is not None:
                self.runtime.tracker.commit_event_route(decision.route_afterstate, decision.forecast_afterstate)
