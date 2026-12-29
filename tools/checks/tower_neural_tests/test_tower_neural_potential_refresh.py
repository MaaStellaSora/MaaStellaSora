"""Confirm potential page changes before committing a refresh or a take."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tower_model_fixtures import tracker_at_quiz

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower.climb_tower_potential.context import Potential, PotentialLayouts
from custom.climb_tower_neural import potential, potential_take, ui_flow
from custom.climb_tower_neural.agent_callbacks import PotentialRefresh
from custom.climb_tower_neural.tower_sampling_collector import record_potential_selection


SUCCEEDED = SimpleNamespace(status=SimpleNamespace(succeeded=True))


class TowerNeuralPotentialRefreshTests(unittest.TestCase):
    def setUp(self):
        self.states = {}
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.data = SimpleNamespace(current_coin=1230, refresh_cost=40, refresh_count=2,
            core_potential=False, potential_count=1, potential_rarities=["rare"])
        self.screen = Mock(context=self.context, image="before")
        self.handler = potential.ModelPotentialHandler(self.screen, self.data, SimpleNamespace())
        self.screen.get_current_coin.side_effect = lambda: self.state().get("coin", 1230)
        self.screen.get_potentials_rarity.side_effect = lambda core: self.state().get("rarities", ["rare"])
        self.screen._recognize.return_value = [SimpleNamespace(box=[1199, 609, 45, 41])]

    def state(self):
        return self.states.get(self.screen.image, {})

    def test_successful_callback_syncs_wallet_once_and_reentry_does_not_refresh_again(self):
        tracker = tracker_at_quiz()
        pending = potential.PotentialRefreshRequest(self.handler, tracker)
        runtime = SimpleNamespace(session=SimpleNamespace(pending_potential_refresh=pending),
            collector=SimpleNamespace(context=lambda context: context), stop_model=Mock())
        self.states["first"] = dict(coin=1190)
        callback = PotentialRefresh(runtime)
        def pipeline(context, entry, observers, **kwargs):
            self.assertEqual(entry, potential.POTENTIAL_NODE + "点击刷新")
            self.assertIsNotNone(observers[potential.POTENTIAL_NODE + "确认刷新"](context, "first"))
            return SUCCEEDED

        with patch.object(ui_flow, "run_observed_task", side_effect=pipeline) as run:
            self.assertTrue(callback.run(self.context, None))
            self.assertTrue(callback.run(self.context, None))
            run.assert_called_once()
        self.assertEqual((tracker.state.coins, self.data.refresh_count), (1190, 3))
        self.assertIs(pending.restored_offer(tracker), self.data)
        self.assertIsNone(pending.restored_offer(SimpleNamespace(state=tracker.state)))
        runtime.stop_model.assert_not_called()

        for recaptured_coin, layout_complete in ((1230, True), (1190, True), (1190, False)):
            with self.subTest(recaptured_coin=recaptured_coin, layout_complete=layout_complete):
                self.setUp()
                self.states["after_three_seconds"] = dict(coin=recaptured_coin, rarities=[])
                self.states["new"] = dict(coin=1190, rarities=["common"] if layout_complete else [])

                def replay(context, entry, observers, **kwargs):

                    def observe(node, frame):
                        return observers[potential.POTENTIAL_NODE + node](context, frame)

                    self.assertIsNone(observe("确认刷新", "first"))
                    self.assertIsNotNone(observe("刷新补点等待", "first"))
                    self.assertIsNone(observe("确认刷新", "after_three_seconds"))
                    self.assertEqual(observe("刷新补点", "after_three_seconds"),
                                     self.screen._recognize.return_value[0].box if recaptured_coin == 1230 else None)
                    accepted = observe("确认刷新", "new")
                    return SimpleNamespace(status=SimpleNamespace(succeeded=accepted is not None))

                with patch.object(ui_flow, "run_observed_task", side_effect=replay):
                    self.assertEqual(self.handler.refresh(), layout_complete)
                self.assertEqual(self.data.current_coin, 1190)
                self.assertEqual(self.data.refresh_count, 3 if layout_complete else 2)


class TowerNeuralPotentialTakeTests(unittest.TestCase):
    def setUp(self):
        self.buttons = [[208, 585, 163, 39], [552, 585, 163, 39], [896, 585, 163, 39]]
        self.record = Mock()
        self.screen = screen = Mock(context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
        # A frame is the slot of the Take button, the name of another page, or None while nothing is recognized.
        screen.get_select_button.side_effect = lambda: (
            [self.buttons[screen.image]] if isinstance(screen.image, int) else [])
        target = Potential(PotentialLayouts()[3][1], index=1, rarity="rare")
        self.pending = potential_take.PendingPotentialTake(target, data=None, tracker=None)

    def finish(self, steps):
        def replay(context, entry, observers, **kwargs):
            self.assertEqual(entry, potential.POTENTIAL_NODE + "选中")
            steps(lambda node, frame: observers[potential.POTENTIAL_NODE + node](context, frame))
            return SUCCEEDED

        with patch.object(ui_flow, "run_observed_task", side_effect=replay), \
                patch.object(potential_take, "classify", side_effect=lambda context, frame, pages:
                             "potential" if isinstance(frame, int) else frame):
            return potential_take.finish_potential_take(self.screen, self.pending, record_selection=self.record)

    def test_the_place_of_the_take_button_alone_selects_and_takes(self):
        def steps(observe):
            for frame in (0, None):
                self.assertIsNone(observe("拿走", frame))
                self.assertEqual(observe("点击选中", frame), [610, 260, 60, 40])  # Clear of the title and level rows.
            self.record.assert_not_called()
            self.assertIsNone(observe("点击选中", 1))
            for _ in range(2):
                self.assertEqual(observe("拿走", 1), self.buttons[1])
            self.record.assert_called_once_with()
            self.assertIsNotNone(observe("确认拿走", "shop"))

        self.assertEqual(self.finish(steps), "shop")

    def test_an_offer_is_new_only_after_the_button_disappeared(self):
        retries = "拿走补点等待", "拿走补点"

        def steps(observe):
            self.assertIsNotNone(observe("拿走", 1))
            self.assertIsNone(observe("确认拿走", 1))
            for node in retries:
                self.assertEqual(observe(node, 1), self.buttons[1])
            self.assertIsNone(observe("确认拿走", None))
            for node in retries:
                self.assertIsNone(observe(node, 1))
            self.assertIsNotNone(observe("确认拿走", 1))

        self.assertEqual(self.finish(steps), "potential")

    def test_no_wait_after_the_take_can_hide_the_gap_between_two_offers(self):
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_potential.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual([nodes[potential.POTENTIAL_NODE + "拿走" + step]["post_delay"]
                          for step in ("", "补点等待", "补点复核", "补点再核", "补点")], [1000] * 5)

    def test_selection_is_recorded_as_one_operation(self):
        collector = Mock(rewards=SimpleNamespace(operation_links=lambda _: (None, None)),
                         stock_scan_id=None, recording=True)
        collector.session.action_scope.side_effect = lambda **_: nullcontext()
        collector.reads.capture.side_effect = lambda *args, **kwargs: nullcontext()
        pending = SimpleNamespace(offer_id="offer", potential=SimpleNamespace(index=1),
            data=SimpleNamespace(params=SimpleNamespace(potential_source="default"), current_coin=40, refresh_cost=0))
        record_potential_selection(collector, pending)
        before, after = collector.emit.call_args_list
        self.assertEqual((before.args, after.args), (("selection_result_attempt",), ("selection_result",)))
        self.assertEqual(after.kwargs["selected_candidate_index"], pending.potential.index)
        collector.cache_selection.assert_called_once_with(pending.potential, "offer", after.kwargs["operation_id"])


if __name__ == "__main__":
    unittest.main()
