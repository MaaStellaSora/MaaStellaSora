"""Event reading, selection and transition evidence for the neural task."""
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from . import RuntimeCallback
from .event_mapping import compatible_questions, match_event
from .event_reader import read_menu_text
from .events import analyze_model_event, read_event_menu, stop_on_incomplete_menu
from .interactor import Interactor
from .pages import BAG_RETURN_PAGES, classify
from .ui_flow import read_until


def _event_choice_record(decision):
    detail = decision.detail
    return dict(question=decision.page_key[0], selected_text=decision.text,
        displayed_consequence=decision.consequence, selected_ui_index=None,
        event_mapping={key: detail[key] for key in (
            "event", "option", "quiz_event_id", "selection_basis", "full_visible_menu", "ocr_missing")
            if key in detail},
        **{key: detail[key] for key in ("floor", "floor_confirmed", "floor_candidates") if key in detail},
        operation_confirmed=False)


def _record_menu(runtime, reading):
    if not reading.choices:
        return None
    observation = runtime.session.observe_event_menu(
        reading.page_key, reading.choices, reading.menu.identity if reading.menu is not None else None)
    runtime.collector.event_menu(observation)
    return observation["event_id"] if observation else None


class EventPrepare(RuntimeCallback, CustomAction):
    """Close pending note evidence before recognizing and scoring an event."""
    def run(self, context, argv):
        context = self.runtime.collector.reads.context(context)
        self.runtime.confirm_start(context, argv.node_name)
        if not self.runtime.ensure_tracker(context, "event"):
            return False
        image = Interactor.capture(context)
        with self.runtime.ui_logs.scope():
            # Inventory consumes the last frame accepted by this wait, and each
            # wallet read publishes evidence. Scoring observes a new frame after
            # inventory work, which can open the bag and return.
            reading = read_event_menu(context, image, self.runtime)
            if context.tasker.stopping:
                return False
            if reading.required_missing:
                _record_menu(self.runtime, reading)
                stop_on_incomplete_menu(context, self.runtime, reading)
                return False
            restored, _ = self.runtime.note_decisions.prepare_decision_inventory(
                context, reading.image, "event", payment_visible=reading.note_payment_visible)
            if not restored:
                self.runtime.stop_model(context, "event_model_inputs_unconfirmed", phase="event", missing=("note_inventory",))
            return restored and not context.tasker.stopping


class Event(RuntimeCallback, CustomRecognition):
    def analyze(self, context, argv):
        context = self.runtime.collector.reads.context(context)
        with self.runtime.ui_logs.scope():
            reading = read_event_menu(context, argv.image, self.runtime)
            if context.tasker.stopping:
                return CustomRecognition.AnalyzeResult(box=None, detail={})
            event_id = _record_menu(self.runtime, reading)
            result = analyze_model_event(context, self.runtime, reading, event_id=event_id, page_key=reading.page_key)
        if result.box is None:
            return result
        decision = self.runtime.session.event_decision
        detail = decision.detail
        selection = self.runtime.session.select_event_choice(decision.event_id, decision.box, _event_choice_record(decision))
        choice_record_id = self.runtime.collector.event_choice(selection, observed_coins=detail.get("observed_coins"))
        self.runtime.note_decisions.before_event(context,
            event_id=selection["event_id"] if selection else None, event_choice_record_id=choice_record_id,
            choice=decision.text, consequence=decision.consequence, note_effect=detail.get("note_effect"),
            model_event_id=detail.get("event"), option_id=detail.get("option"),
            floor=detail.get("floor"), floor_confirmed=detail.get("floor_confirmed", False),
            floor_candidates=detail.get("floor_candidates", ()))
        return result


class NoteEventClick(RuntimeCallback, CustomAction):
    # Pipeline owns all three observation windows and the single retry.
    FIRST_CLICK = "星塔_神经网络_事件_点击"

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

    def run(self, context, argv):
        context = self.runtime.collector.reads.context(context)
        tracker = self.runtime.tracker
        cached = self.runtime.session.event_decision
        if tracker is None or cached is None or context.tasker.stopping:
            return False
        restored, inventory_navigation = self.runtime.note_decisions.prepare_event_inventory(context)
        if inventory_navigation or not restored:
            # A bag visit invalidates the old input frame. Locate the same
            # option again before issuing this event's initial click.
            evidence = read_until(context, lambda ctx, image: self._current_choice(ctx, image, cached))
            if evidence is None:
                return False
            evidence["selection_basis"] = "returned_menu_recognition"
        else:
            box = list(argv.box)
            if box != cached.box:
                return False
            evidence = dict(actual_box=box, selected_ui_index=cached.index, selection_basis="decision_recognition")
        if context.tasker.stopping:
            return False

        retry_allowed = False
        previous_transition = transition = None
        transition_seen = False
        pages = BAG_RETURN_PAGES | {"settlement"}
        # A hit here only selects a Pipeline branch. The graph owns both clicks.
        marker = [0, 0, 1, 1]

        def finish_waiting(context, image):
            nonlocal previous_transition, transition, transition_seen
            page = classify(context, image, candidates=pages)
            current = page if page in pages and page != "event" else None
            if current is not None:
                transition_seen = True
                if current == previous_transition:
                    transition = current
                    return marker
            previous_transition = current
            return None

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

        result = Interactor.run_observed_task(context, self.FIRST_CLICK, {
            "星塔_神经网络_事件_结束等待": finish_waiting,
            "星塔_神经网络_事件_检查补点": check_retry,
            "星塔_神经网络_事件_补点": retry_target,
        }, overrides={
            self.FIRST_CLICK: {"action": {"type": "Click", "param": {"target": evidence["actual_box"]}}},
        })
        if context.tasker.stopping:
            return False
        if transition is None:
            click = context.get_node_data(self.FIRST_CLICK) or {}
            budget = click.get("post_delay", 0) + click.get("timeout", 0)
            self.runtime.stop_model(context, "event_transition_unconfirmed", phase="event",
                missing=("stable_event_page_transition",), timeout=budget / 1000)
            return False
        if not (result and result.status.succeeded):
            return False
        confirmed = self.runtime.session.confirm_event_click(cached)
        if confirmed is not None:
            decision = confirmed.decision
            self.runtime.notes.confirm_event_choice(event_id=decision.event_id,
                result_after_click=transition == "note_confirm")
            self.runtime.collector.event_clicked(confirmed.observation, dict(evidence, node_name=argv.node_name,
                decision_box=decision.box, confirmation_basis="stable_event_page_transition"))
            if self.runtime.tracker is not None:
                self.runtime.tracker.commit_event_route(decision.route_afterstate, decision.forecast_afterstate)
        return True
