"""Model event choices and matched official quiz answers."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from maa.custom_recognition import CustomRecognition
from .interactor import Interactor
from .ui_flow import read_until

from .decision_log import ForecastState
from .event_mapping import match_event
from .event_reader import EVENT_MENU_NODE, read_menu_text
from .event_rules import QUIZZES, quiz_correct_option
from .language import normalize_language

if TYPE_CHECKING:
    from .route_state import RouteState


def _read_event_coins(context, image, *, on_wallet=None):
    # The icon moves with the wallet when the note bar expands.
    node = "星塔_神经网络_定位事件钱包"
    icon = context.run_recognition(node, image)
    if not icon or not icon.hit:
        if on_wallet is not None:
            on_wallet(dict(coin=None, coin_complete=False, recognition_status="missing", conflicts=[],
                           native_reco_id=None))
        return None
    dx, dy, width, height = context.get_node_data(node)["attach"]["amount_roi_offset"]
    x, y, _, _ = icon.best_result.box
    screen = Interactor(context, on_wallet=on_wallet)
    screen.image = image
    amount = screen.get_current_coin(roi=[x + dx, y + dy, width, height])
    return amount if amount >= 0 else None


@dataclass
class EventMenuRead:
    image: object = None
    question: str = ""
    choices: list = field(default_factory=list)
    coins: int | None = None
    missing: list = field(default_factory=list)
    attempts: int = 0
    menu: object = None

    @property
    def quiz_id(self):
        if self.menu is not None and self.menu.event_id in QUIZZES:
            return self.menu.event_id
        return None

    @property
    def page_key(self):
        """Ordered menu text, independent of the current click boxes."""
        return self.question, tuple((choice.text, choice.consequence)
                                    for choice in self.choices)

    @property
    def required_missing(self):
        # A matched quiz answer does not depend on the wallet.
        return [name for name in self.missing if self.quiz_id is None or name != "coin"]

    def ocr_details(self):
        missing = ([] if self.question else ["question"]) + ([] if self.choices else ["choices"])
        if self.coins is None:
            missing.append("coin")
        for field in ("text", "consequence"):
            if any(not getattr(choice, field)
                   or not choice.observations.get(field, {}).get("complete", True) for choice in self.choices):
                missing.append(f"choice_{field}")
        return dict(ocr_missing=missing, ocr_complete=not missing, ocr_attempts=self.attempts,
                    observed_coins=self.coins)

    @property
    def note_payment_visible(self):
        return self.menu is not None and any((row.get("note_effect") or {}).get("operation") == "spend"
            for row in self.menu.visible_options)


def read_event_menu(context, image, runtime):
    node = context.get_node_data(EVENT_MENU_NODE) or {}
    lang = normalize_language(node.get("attach", {}).get("lang_type", "cn"))
    latest = EventMenuRead(image=image, missing=["choices", "coin"])

    def observe(context, image):
        nonlocal latest
        if context.tasker.stopping:
            return None
        question, choices = read_menu_text(context, image, lang)
        with runtime.collector.reads.capture("event_wallet"):
            coins = _read_event_coins(context, image, on_wallet=runtime.observe_wallet)
        matched = match_event(choices, question=question, language=lang)
        missing = [] if matched else ["event_mapping" if choices else "choices"]
        if coins is None:
            missing.append("coin")
        latest = EventMenuRead(image, question, choices, coins, missing, latest.attempts + 1,
                               menu=runtime.event_policy.menu(choices, matched) if matched else None)
        return latest if not latest.required_missing else None

    read_until(context, observe, initial_image=image)
    return latest


@dataclass(frozen=True, slots=True)
class EventDecision:
    page_key: tuple
    menu_identity: tuple
    index: int
    detail: dict
    event_id: str | None
    route_afterstate: RouteState
    forecast_afterstate: ForecastState

    @property
    def box(self):
        return self.detail["selected_box"]

    @property
    def text(self):
        return self.page_key[1][self.index][0]

    @property
    def consequence(self):
        return self.page_key[1][self.index][1]


@dataclass(frozen=True, slots=True)
class EventEvaluation:
    result: CustomRecognition.AnalyzeResult
    afterstate: tuple[RouteState, ForecastState] | None = None


def _finish_event_result(evaluation, session, reading, event_id, page_key):
    result = evaluation.result
    detail = dict(result.detail) if isinstance(result.detail, dict) else {}
    detail.update(reading.ocr_details())
    if evaluation.afterstate is not None:
        detail["selected_box"] = list(result.box)
        session.cache_event_decision(EventDecision(page_key, reading.menu.identity,
            detail["selected_ui_index"], detail, event_id, *evaluation.afterstate))
    return CustomRecognition.AnalyzeResult(box=result.box, detail=detail)


def _same_event_read(cached, menu_identity, coins, note_revision):
    return (cached is not None and cached.menu_identity == menu_identity and cached.detail.get("observed_coins") == coins
            and cached.detail.get("note_revision") == note_revision)


def _stop_event(context, runtime, reason, missing, **observed):
    runtime.stop_model(context, reason, phase="event", missing=missing, **observed)
    return CustomRecognition.AnalyzeResult(box=None, detail={
        "policy_mode": "model", "model_decision_recorded": False,
        "stopped": True, "reason": reason, "missing": list(missing)})


def stop_on_incomplete_menu(context, runtime, reading):
    runtime.session.cache_event_decision(None)
    missing = reading.required_missing
    reason = "event_mapping_unavailable" if "event_mapping" in missing else "event_observation_incomplete"
    return _stop_event(context, runtime, reason, missing, ocr_attempts=reading.attempts, question=reading.question)


def _publish_choice(context, question, choice):
    """Preserve the event text expected by the shared potential reader."""
    context.override_pipeline({EVENT_MENU_NODE: {"attach": {
        "last_question": question, "last_choice": choice.text, "last_consequence": choice.consequence
    }}})


def analyze_model_event(context, runtime, reading, *, event_id, page_key):
    tracker = runtime.require_tracker()
    session = runtime.session
    if context.tasker.stopping:
        return CustomRecognition.AnalyzeResult(box=None, detail={})
    choices, coins = reading.choices, reading.coins
    if reading.required_missing:
        result = stop_on_incomplete_menu(context, runtime, reading)
        return _finish_event_result(EventEvaluation(result), session, reading, event_id, page_key)
    inventory = runtime.notes.inventory_counts()
    joint = getattr(runtime, "joint", None)
    note_status = runtime.notes.input_status()
    note_revision = (tuple(sorted(inventory.items())) if inventory is not None else None,
                     joint.history.revision if joint is not None else None,
                     note_status["complete"], note_status["reason"])
    menu = reading.menu
    cached = session.event_decision
    if _same_event_read(cached, menu.identity, coins, note_revision):
        box = choices[cached.index].box
        detail = dict(cached.detail, selected_box=list(box), **reading.ocr_details())
        session.cache_event_decision(replace(cached, page_key=page_key, detail=detail, event_id=event_id))
        return CustomRecognition.AnalyzeResult(box=box, detail=detail)
    try:
        preview = tracker.preview_event_route(coins, observed_event=menu.event_id)
        session.cache_event_decision(None)
        evaluation = _evaluate_model_menu(context, runtime, tracker, reading, preview)
        if evaluation.afterstate is not None:
            route, _ = evaluation.afterstate
            evaluation.result.detail.update(route.event_location(), note_revision=note_revision)
        return _finish_event_result(evaluation, session, reading, event_id, page_key)
    except ValueError as error:
        session.cache_event_decision(None)
        result = _stop_event(context, runtime, "event_model_inputs_unconfirmed", ["model_state"],
                             observed_error=str(error))
        return _finish_event_result(EventEvaluation(result), session, reading, event_id, page_key)


def _select_quiz_answer(context, runtime, tracker, reading, preview):
    menu, question, choices, quiz_id = reading.menu, reading.question, reading.choices, reading.quiz_id
    oid = quiz_correct_option(quiz_id)
    index = next(i for i, option in menu.option_indices.items() if option == oid)
    choice = choices[index]
    _publish_choice(context, question, choice)
    menu.visible_options[index]["reason"] = "official_answer_rule"
    route = preview.route.selected_event(quiz_id, oid)
    detail = menu.mapping(tracker.model, runtime.event_policy.event_policy_id,
        decision_method="official_answer_rule", selected_ui_index=index)
    detail.update(model_decision_recorded=False, selection_basis="official_answer_rule", quiz_event_id=quiz_id)
    return EventEvaluation(CustomRecognition.AnalyzeResult(box=choice.box, detail=detail), (route, preview.forecast))


def _evaluate_model_menu(context, runtime, tracker, reading, preview):
    policy = runtime.event_policy
    if reading.quiz_id is not None:
        return _select_quiz_answer(context, runtime, tracker, reading, preview)
    menu, question, choices = reading.menu, reading.question, reading.choices
    if not tracker.identity_pools.available:
        return EventEvaluation(_stop_event(context, runtime, "event_model_inputs_unconfirmed", ["complete_pool_catalogue"]))
    menu = policy.prepare(menu, preview.route.state, preview.route.state.coins)
    route = replace(preview.route, state=menu.state)
    by_option = {oid: index for index, oid in menu.option_indices.items()}
    labels = {a: choices[by_option[0 if a.kind == "SKIP_EVENT" else a.index]].text for a in menu.actions}
    decision_context = runtime.decision_context("event", dict(policy.decision_context(menu),
        question=question, choices=[dict(text=choice.text, consequence=choice.consequence,
                                        box=list(choice.box)) for choice in choices]))
    decision = tracker.score_menu(route, menu.actions, labels, decision_context=decision_context, forecast=preview.forecast)
    action = decision.selected.action
    oid = 0 if action.kind == "SKIP_EVENT" else action.index
    choice = choices[by_option[oid]]
    _publish_choice(context, question, choice)
    route = route.selected_event(menu.event_id, oid)
    detail = menu.mapping(tracker.model, policy.event_policy_id,
        decision_method="model_argmax", selected_ui_index=by_option[oid], decision=decision)
    detail["value_model"] = tracker.model.model_id
    forecast = ForecastState(decision.expected_total, decision)
    return EventEvaluation(CustomRecognition.AnalyzeResult(box=choice.box, detail=detail), (route, forecast))
