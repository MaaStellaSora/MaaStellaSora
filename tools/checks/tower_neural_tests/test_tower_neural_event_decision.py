"""One event decision serves repeated recognition and its confirmed UI click."""
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import event_callbacks, events
from custom.climb_tower_neural.event_mapping import TEXT, match_event
from custom.climb_tower_neural.event_menu import EventMenu
from custom.climb_tower_neural.event_reader import _centered_rows
from custom.climb_tower_neural.joint.runtime import JointRuntime
from custom.climb_tower_neural.sampling_data import SamplingCollector
from custom.climb_tower_neural.scoring import ActionScore, Decision
from custom.climb_tower_neural.session import RunSession
from tower_model_fixtures import tracker_at_quiz


def event_fixture():
    tracker = tracker_at_quiz()
    session = RunSession()
    session.begin_run()
    collector = SamplingCollector(ROOT, Mock(), session=session)
    collector.enabled = True
    collector.journal = SimpleNamespace(run_confirmed=True)
    collector.emit = Mock(side_effect=lambda event, **fields: event)
    collector.event_clicked = Mock(wraps=collector.event_clicked)
    tracker.model.concerto_weight = 1.0

    def decide(state, actions, **inputs):
        values = tuple(ActionScore(action, score, 6 + score, score, 0)
                       for action, score in zip(actions, map(float, range(len(actions), 0, -1))))
        return Decision(values[0], 0, values, (values[0].expected_total, ()))

    # Keep the real tracker, route transaction, policy and public decision path;
    # only the neural estimates and Maa frame/click boundary are supplied.
    tracker.model.decide = Mock(side_effect=decide)
    node = dict(attach={})
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
        get_node_data=lambda name: node,
        run_action=Mock(return_value=SimpleNamespace(success=True)))
    runtime = SimpleNamespace(tracker=tracker, require_tracker=lambda: tracker, session=session,
        stop_model=Mock(),
        observe_wallet=Mock(),
        ui_logs=SimpleNamespace(scope=nullcontext),
        collector=collector,
        notes=SimpleNamespace(unread_reason=None, before_event=Mock(),
                              inventory_counts=dict,
                              confirm_event_choice=Mock()),
        note_decisions=SimpleNamespace(prepare_event_inventory=Mock(return_value=(True, False))))
    runtime.joint = JointRuntime(runtime)
    argv = SimpleNamespace(node_name="星塔_节点_进行对话选择_agent", image=object(), box=None)
    return tracker, runtime, context, argv


def menu_choices(pairs):
    return [SimpleNamespace(text=text, consequence=effect, box=[10, 100 + index * 60, 200, 40], observations={})
            for index, (text, effect) in enumerate(pairs)]


def menu_read(*, coins=480, event=101):
    catalogue = TEXT["cn"]
    question = catalogue["questions"][str(event)][0]
    options = (11601, 11603, 11604) if event == 116 else tuple(event * 100 + i for i in (1, 2, 3))
    rows = [catalogue["options"][str(oid)] for oid in options]
    choices = menu_choices((row["labels"][0], re.sub(r"<sprite[^>]*>|！$", "", row["consequence"])) for row in rows)
    matched = match_event(choices, question=question, language="cn")
    return events.EventMenuRead(question=question, choices=choices, coins=coins, attempts=1,
        missing=["coin"] if coins is None else [], menu=EventMenu.observed(choices, matched))


def analyze_event(runtime, context, argv, reading):
    with patch.object(event_callbacks, "read_event_menu", return_value=reading):
        return event_callbacks.Event(runtime).analyze(context, argv)


class TowerNeuralEventDecisionTests(unittest.TestCase):
    def test_stopping_by_hand_during_the_bag_visit_is_not_a_model_stop(self):
        _, runtime, context, argv = event_fixture()
        runtime.confirm_start, runtime.ensure_tracker = Mock(), Mock(return_value=True)

        def stopped(*args, **kwargs):
            context.tasker.stopping = True
            return False, None

        runtime.note_decisions.prepare_decision_inventory = stopped
        with patch.object(event_callbacks.ui_flow, "capture"), \
                patch.object(event_callbacks, "read_event_menu", return_value=menu_read()):
            self.assertFalse(event_callbacks.EventPrepare(runtime).run(context, argv))
        runtime.stop_model.assert_not_called()

    def test_ignored_click_retries_latest_choice_and_commits_only_after_transition(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker.route
        forecast_before = tracker.decision_output.snapshot()
        decide = tracker.model.decide.side_effect

        def score_preview(state, *args, **kwargs):
            self.assertEqual(state.phase, "EVENT")
            self.assertIs(tracker.route, before)
            self.assertEqual(tracker.decision_output.snapshot(), forecast_before)
            return decide(state, *args, **kwargs)

        def record_preview(*args, **kwargs):
            self.assertIs(tracker.route, before)
            self.assertEqual(tracker.decision_output.snapshot(), forecast_before)

        tracker.model.decide.side_effect = score_preview
        tracker.decision_output.collector = Mock(recording=True, model_decision=Mock(side_effect=record_preview))
        runtime.confirm_start = Mock()
        runtime.ensure_tracker = Mock(return_value=True)
        runtime.ui_logs = SimpleNamespace(scope=nullcontext)
        runtime.note_decisions.prepare_decision_inventory = Mock(return_value=(True, True))
        prepared = menu_read()
        prepared.image = object()
        with patch.object(event_callbacks.ui_flow, "capture", return_value=prepared.image), \
                patch.object(event_callbacks, "read_event_menu", return_value=prepared) as read:
            self.assertTrue(event_callbacks.EventPrepare(runtime).run(context, argv))
        read.assert_called_once_with(context, prepared.image, runtime)
        runtime.note_decisions.prepare_decision_inventory.assert_called_once_with(
            context, prepared.image, "event", payment_visible=False)
        analyze_event(runtime, context, argv, menu_read())
        reading = menu_read(coins=500)
        analyze_event(runtime, context, argv, reading)
        first_decision = runtime.session.event_decision
        event_id = first_decision.event_id
        reading = menu_read(coins=500)
        reading.choices[0].box = [20, 110, 200, 40]
        argv.box = analyze_event(runtime, context, argv, reading).box
        self.assertEqual(argv.box, reading.choices[0].box)
        self.assertEqual(runtime.session.event_decision.event_id, event_id)
        self.assertEqual(tracker.model.decide.call_count, 2)
        # Changed OCR evidence is a second observation of the same menu.
        reading.choices[0].observations = {"text": {"complete": True}}
        argv.box = analyze_event(runtime, context, argv, reading).box
        self.assertEqual(runtime.session.event_decision.event_id, event_id)
        self.assertEqual(runtime.collector.emit.call_args.args, ("event_menu_reobserved",))
        self.assertIs(runtime.session.event_decision.route_afterstate, first_decision.route_afterstate)
        event_id = runtime.session.event_decision.event_id
        self.assertIsNone(runtime.session.confirm_event_click(first_decision))
        self.assertFalse(runtime.session.event_snapshot().clicked)
        self.assertEqual(tracker.decision_output.snapshot(), forecast_before)
        self.assertEqual(tracker.model.decide.call_count, 2)
        self.assertEqual(runtime.notes.before_event.call_args.args[0], event_id)
        choices = deepcopy(reading.choices)
        choices[0].box = [30, 120, 200, 40]
        choices[0].text = choices[0].text.replace(choices[0].text[0], "叽", 1)
        retry_target = choices[0].box
        choices.reverse()
        pipeline_path = ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_event.json"
        pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
        targets = []
        click = event_callbacks.NoteEventClick(runtime)
        def run_frames(_context, entry, observers, *, overrides):
            targets.append(overrides[entry]["action"]["param"]["target"])
            prefix = "星塔_神经网络_事件_"
            self.assertEqual(pipeline[entry]["post_delay"] + pipeline[entry]["timeout"], 30000)
            self.assertNotIn("on_error", pipeline[entry])
            self.assertEqual(pipeline[entry]["next"], [
                prefix + "结束等待", prefix + "检查补点"])
            wait = pipeline[prefix + "检查补点"]
            recheck = pipeline[prefix + "复核补点"]
            self.assertEqual(wait["post_delay"] + recheck["post_delay"], 3000)
            self.assertEqual(wait["next"], [prefix + "结束等待", prefix + "复核补点"])
            self.assertEqual(recheck["next"], [prefix + "结束等待", prefix + "补点"])
            self.assertNotIn("on_error", wait)
            self.assertIsNone(observers[prefix + "结束等待"](context, "event"))
            self.assertIsNotNone(observers[prefix + "检查补点"](context, "event"))
            targets.append(observers[prefix + "补点"](context, "event"))
            self.assertEqual(tracker.route, before)
            runtime.collector.event_clicked.assert_not_called()
            self.assertFalse(runtime.session.event_snapshot().clicked)
            self.assertIsNotNone(observers[prefix + "结束等待"](context, "field"))
            return SimpleNamespace(status=SimpleNamespace(succeeded=True))

        with patch.object(event_callbacks, "classify", side_effect=lambda ctx, image, pages: image), \
                patch.object(event_callbacks, "on_page", side_effect=lambda ctx, image, page: image == page), \
                patch.object(event_callbacks, "read_menu_text", return_value=(reading.question, choices)), \
                patch.object(event_callbacks.ui_flow, "run_observed_task", side_effect=run_frames):
            self.assertTrue(click.run(context, argv))
        self.assertEqual(targets, [argv.box, retry_target])
        self.assertEqual((tracker.route.pending_event, tracker.state.coins), ((101, 10101), 500))
        runtime.notes.confirm_event_choice.assert_called_once_with(event_id=event_id, result_after_click=False)
        runtime.collector.event_clicked.assert_called_once()
        clicked_id, evidence = runtime.collector.event_clicked.call_args.args
        self.assertEqual(clicked_id, event_id)
        event = runtime.collector.event_record_context()
        self.assertEqual(event["event_id"], event_id)
        self.assertTrue(event["clicked"])
        self.assertEqual(event["selection"]["selected_box"], argv.box)
        choice, = [c.kwargs for c in runtime.collector.emit.call_args_list if c.args == ("event_choice",)]
        self.assertEqual(choice["selected_text"], reading.choices[0].text)
        self.assertEqual(choice["event_mapping"]["event"], 101)
        self.assertEqual(choice["event_mapping"]["option"], 10101)
        self.assertIsNone(runtime.session.event_decision)
        self.assertTrue(runtime.session.event_snapshot().clicked)
        self.assertEqual(tracker.decision_output.snapshot(), first_decision.forecast_afterstate)
        self.assertEqual([call.kwargs["decision_index"] for call in
            tracker.decision_output.collector.model_decision.call_args_list], [1, 2])
        self.assertEqual((evidence["selection_basis"], evidence["actual_box"]), ("retry_menu_recognition", retry_target))
        self.assertFalse(click.run(context, argv))
        context.run_action.assert_not_called()
        before = tracker.route
        forecast_before = tracker.decision_output.snapshot()
        analyze_event(runtime, context, argv, menu_read(coins=500))
        self.assertEqual(tracker.model.decide.call_count, 3)
        runtime.stop_model.assert_not_called()

    def test_unconfirmed_event_target_stops_before_click_unless_cancelled(self):
        for bag, stop, missing in [(False, False, "event_choice_box"), (True, False, "returned_event_menu"),
                                   (True, True, None)]:
            tracker, runtime, context, argv = event_fixture()
            argv.box = [0, 0, 1, 1]
            analyze_event(runtime, context, argv, menu_read())
            runtime.note_decisions.prepare_event_inventory.return_value = (True, bag)

            def reread(*args):
                context.tasker.stopping = stop

            with patch.object(event_callbacks.ui_flow, "observe_frame", side_effect=reread), patch.object(
                    event_callbacks.ui_flow, "run_observed_task") as click:
                self.assertFalse(event_callbacks.NoteEventClick(runtime).run(context, argv))
            click.assert_not_called()
            runtime.notes.confirm_event_choice.assert_not_called()
            if stop:
                runtime.stop_model.assert_not_called()
            else:
                runtime.stop_model.assert_called_once_with(context, "event_choice_unconfirmed", phase="event",
                    missing=(missing,), event_id=runtime.session.event_decision.event_id,
                    event_mapping=dict(event=101, option=10101))

    def test_manual_stop_during_event_transition_leaves_choice_uncommitted(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker.route
        argv.box = analyze_event(runtime, context, argv, menu_read()).box

        def stop_during_transition(_context, entry, _observers, *, overrides):
            self.assertEqual(overrides[entry]["action"]["param"]["target"], argv.box)
            context.tasker.stopping = True

        with patch.object(event_callbacks.ui_flow, "run_observed_task", side_effect=stop_during_transition):
            self.assertFalse(event_callbacks.NoteEventClick(runtime).run(context, argv))
        context.run_action.assert_not_called()
        runtime.notes.confirm_event_choice.assert_not_called()
        runtime.collector.event_clicked.assert_not_called()
        self.assertFalse(runtime.session.event_snapshot().clicked)
        self.assertIsNotNone(runtime.session.event_decision)
        self.assertEqual(tracker.route, before)
        runtime.stop_model.assert_not_called()

    def test_quiz_without_wallet_keeps_matched_official_answer_and_pending_transaction(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker.route
        reading = menu_read(coins=None, event=116)

        result = analyze_event(runtime, context, argv, reading)

        self.assertEqual(result.box, reading.choices[1].box)
        self.assertEqual((result.detail["event"], result.detail["option"]), (116, 11603))
        self.assertEqual(result.detail["decision_method"], "official_answer_rule")
        self.assertEqual(result.detail["ocr_missing"], ["coin"])
        self.assertIsNone(result.detail["observed_coins"])
        tracker.model.decide.assert_not_called()
        self.assertEqual(tracker.route, before)
        confirmed = runtime.session.confirm_event_click(runtime.session.event_decision)
        tracker.commit_event_route(confirmed.route_afterstate, confirmed.forecast_afterstate)
        self.assertEqual(tracker.route.pending_event, (116, 11603))
        self.assertTrue(tracker.route.coins_uncertain)
        runtime.stop_model.assert_not_called()

    def test_event_without_navigation_keeps_preparation_wallet_and_reads_scoring_frame(self):
        _, runtime, context, argv = event_fixture()
        prepared = menu_read(coins=480, event=104)
        scored = menu_read(coins=500, event=104)
        preparation_image = object()
        observed = []
        runtime.confirm_start = Mock()
        runtime.ensure_tracker = Mock(return_value=True)
        runtime.note_decisions.prepare_decision_inventory = Mock(return_value=(True, False))
        runtime.observe_wallet = lambda coins: observed.append(coins)

        def wallet(_context, image, *, on_wallet):
            coins = 480 if image is preparation_image else 500
            on_wallet(coins)
            return coins

        with patch.object(event_callbacks.ui_flow, "capture", return_value=preparation_image), \
                patch.object(events, "read_menu_text", side_effect=[
                    (prepared.question, prepared.choices), (scored.question, scored.choices)]), \
                patch.object(events, "_read_event_coins", side_effect=wallet):
            self.assertTrue(event_callbacks.EventPrepare(runtime).run(context, argv))
            result = event_callbacks.Event(runtime).analyze(context, argv)
        self.assertEqual(observed, [480, 500])
        self.assertEqual(result.detail["observed_coins"], 500)
        runtime.note_decisions.prepare_decision_inventory.assert_called_once_with(
            context, preparation_image, "event", payment_visible=True)

    def test_live_music_menu_resolves_corrupt_icon_and_uses_rule_cost(self):
        tracker, runtime, context, argv = event_fixture()
        question = "听完这段音乐......你可能会有意外的收获。"
        choices = menu_choices((
            ("认真倾听。", "消耗50✓，获得5个随机音符"),
            ("随意倾听。", "50%概率恢复30%生命，50%概率获得5个随机音符"),
        ))
        with patch.object(events, "read_menu_text", return_value=(question, choices)), \
                patch.object(events, "_read_event_coins", return_value=986):
            result = event_callbacks.Event(runtime).analyze(context, argv)
        self.assertEqual((result.detail["event"], result.detail["option"], result.box), (120, 12001, choices[0].box))
        action = tracker.model.decide.call_args.args[1][0]
        self.assertEqual((action.index, action.price), (12001, 50))
        self.assertEqual(result.detail["note_effect"]["count"], 5)
        choices[0].text = ""
        with patch.object(events, "read_menu_text", return_value=(question, choices)), \
                patch.object(events, "_read_event_coins", return_value=986):
            partial = event_callbacks.Event(runtime).analyze(context, argv)
        self.assertEqual((partial.detail["option"], partial.detail["ocr_missing"]), (12001, ["choice_text"]))
        tracker.model.decide.assert_called_once()
        choices[0].consequence = "消耗500✓，获得5个随机音符"
        self.assertIsNone(match_event(choices, question=question, language="cn"))

    def test_menu_layout_distinguishes_fewer_rows_from_a_missed_anchor(self):
        def anchors(*positions):
            return [SimpleNamespace(box=[718, y, 28, 24]) for y in positions]

        for positions in ((345, 455), (290, 400, 510), (235, 345, 455, 565)):
            self.assertTrue(_centered_rows(anchors(*positions), 412, 110))
            self.assertFalse(_centered_rows(anchors(*positions[:-1]), 412, 110))


if __name__ == "__main__":
    unittest.main()
