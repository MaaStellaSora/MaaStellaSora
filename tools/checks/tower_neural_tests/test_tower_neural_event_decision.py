"""One event decision serves repeated recognition and its confirmed UI click."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from maa.custom_recognition import CustomRecognition
from custom.climb_tower_neural import agent_callbacks, events
from custom.climb_tower_neural.event_policy import EventMenu, EventPolicy
from custom.climb_tower_neural.interactor import FrameObservation
from custom.climb_tower_neural.joint.runtime import JointRuntime
from custom.climb_tower_neural.value_model import sim
from test_tower_neural_wallet_state import tracker_at_quiz


def event_fixture():
    tracker = tracker_at_quiz()
    tracker.model.versions = {"policy_mode": "potential_only"}
    tracker.model.concerto_weight = 1.0

    def decide(state, actions, preset, **inputs):
        values = [dict(action=sim.action_key(action), action_record=sim.to_jsonable(action),
                       predicted_value=float(len(actions) - index),
                       expected_total=float(6 + len(actions) - index))
                  for index, action in enumerate(actions)]
        return dict(action_record=values[0]["action_record"], values=values,
                    expected_total=values[0]["expected_total"], ordinary_score=0)

    # Keep the real tracker, route transaction, policy and public decision path;
    # only the neural estimates and Maa frame/click boundary are supplied.
    tracker.model.decide = Mock(side_effect=decide)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
        override_pipeline=Mock(), run_action=Mock(return_value=SimpleNamespace(success=True)))
    runtime = SimpleNamespace(tracker=tracker, require_tracker=lambda: tracker,
        event_policy=EventPolicy(), stop_model=Mock(),
        decision_context=lambda kind, payload: deepcopy(dict(payload, kind=kind)),
        collector=SimpleNamespace(context=lambda value: value, event_clicked=Mock()),
        notes=SimpleNamespace(prepare_event_inventory=Mock(return_value=(True, False)),
                              confirm_event_choice=Mock()))
        notes=SimpleNamespace(input_status=lambda: dict(complete=True, reason=None, revision=1),
                              inventory_counts=lambda: None,
                              confirm_event_choice=Mock()),
        note_decisions=SimpleNamespace(prepare_event_inventory=Mock(return_value=(True, False)), before_event=Mock()))
    runtime.joint = JointRuntime(runtime)
    argv = SimpleNamespace(node_name="星塔_节点_进行对话选择_agent", image=object(), box=None)
    return tracker, runtime, context, argv


def menu_read(*, coins=480, quiz=False):
    choices = [SimpleNamespace(text=f"option-{index}", consequence=f"effect-{index}",
        available=True, box=[10, 100 + index * 60, 200, 40], observations={})
        for index in range(3)]
    options = [dict(ui_index=index, model_option_id=10101 + index, available=True,
                    evaluation_status="not_evaluated", reason="model_value_not_recorded")
               for index in range(3)]
    menu = EventMenu(None if quiz else 101, {} if quiz else {i: 10101 + i for i in range(3)}, options)
    answer = CustomRecognition.AnalyzeResult(box=choices[1].box, detail={"official_rule": True}) if quiz else None
    return events.EventMenuRead(question="same visible question", choices=choices,
        coins=coins, attempts=1, missing=["coin"] if coins is None else [],
        menu=menu, quiz_id=116 if quiz else None, answer=answer)


class TowerNeuralEventDecisionTests(unittest.TestCase):
    def test_click_commits_latest_choice_only_after_confirmed_transition(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker._event_snapshot()
        events.analyze_model_event(None, context, argv, runtime, reading=menu_read())
        result = events.analyze_model_event(None, context, argv, runtime, reading=menu_read(coins=500))
        argv.box = result.box
        click = agent_callbacks.NoteEventClick(runtime)

        def run_frames(entry, override):
            self.assertEqual(override[entry]["timeout"], 30000)
            slot = override["星塔_神经网络_交互_观察"]["recognition"]["param"]["custom_recognition_param"]
            observer = FrameObservation()
            # Menu repetitions and an isolated field frame must not confirm or resend a click.
            for page in ["event"] * 6 + [None, "field", "event", "field"]:
                frame = SimpleNamespace(image=page, custom_recognition_param=slot)
                self.assertIsNone(observer.analyze(context, frame))
                self.assertEqual(tracker._event_snapshot(), before)
                context.run_action.assert_called_once()
                runtime.collector.event_clicked.assert_not_called()
            self.assertIsNotNone(observer.analyze(context, frame))

        context.run_task = run_frames
        with patch.object(agent_callbacks, "classify", side_effect=lambda ctx, image, **kwargs: image):
            self.assertTrue(click.run(context, argv))
        self.assertEqual(tracker.pending_event, (101, 10101))
        self.assertEqual(tracker.state.coins, 500)
        runtime.notes.confirm_event_choice.assert_called_once()
        runtime.collector.event_clicked.assert_called_once()
        self.assertFalse(click.run(context, argv))
        context.run_action.assert_called_once()

        # A separately confirmed event with the same menu/wallet is a new
        # decision, even though its visible text matches the previous event.
        events.analyze_model_event(None, context, argv, runtime, reading=menu_read(coins=500))
        self.assertEqual(tracker.model.decide.call_count, 3)
        runtime.stop_model.assert_not_called()

    def test_manual_stop_during_event_transition_leaves_choice_uncommitted(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker._event_snapshot()
        argv.box = events.analyze_model_event(None, context, argv, runtime, reading=menu_read()).box

        def stop_during_transition(entry, override):
            context.tasker.stopping = True

        context.run_task = stop_during_transition
        self.assertFalse(agent_callbacks.NoteEventClick(runtime).run(context, argv))
        context.run_action.assert_called_once()
        runtime.notes.confirm_event_choice.assert_not_called()
        runtime.collector.event_clicked.assert_not_called()
        self.assertIsNotNone(tracker.event_page_cache)
        self.assertEqual(tracker._event_snapshot(), before)
        runtime.stop_model.assert_not_called()

    def test_quiz_without_wallet_keeps_matched_official_answer_and_pending_transaction(self):
        tracker, runtime, context, argv = event_fixture()
        before = tracker._event_snapshot()
        reading = menu_read(coins=None, quiz=True)

        result = events.analyze_model_event(None, context, argv, runtime, reading=reading)

        self.assertEqual(result.box, reading.answer.box)
        self.assertEqual((result.detail["event"], result.detail["option"]), (116, 11603))
        self.assertEqual(result.detail["decision_method"], "official_answer_rule")
        self.assertEqual(result.detail["ocr_missing"], ["coin"])
        self.assertIsNone(result.detail["observed_coins"])
        tracker.model.decide.assert_not_called()
        self.assertEqual(tracker._event_snapshot(), before)
        tracker.event_action_confirmed()
        self.assertEqual(tracker.pending_event, (116, 11603))
        self.assertTrue(tracker.coins_uncertain)
        runtime.stop_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
