"""Confirm potential page changes before committing a refresh or a take."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_tower_neural_wallet_state import tracker_at_quiz

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower.climb_tower_potential.context import Potential, PotentialLayouts
from custom.climb_tower_neural import potential, potential_take
from custom.climb_tower_neural.agent_callbacks import PotentialRefresh
from custom.climb_tower_neural.interactor import Interactor
from custom.climb_tower_neural.potential_reading import NeuralPotentialInteractor
from custom.climb_tower_neural.sampling_evidence import ReadEvidence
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
        runtime = SimpleNamespace(pending_potential_refresh=pending,
            collector=SimpleNamespace(context=lambda context: context), stop_model=Mock())
        self.states["first"] = dict(coin=1190)
        callback = PotentialRefresh(runtime)
        def pipeline(context, entry, observers, **kwargs):
            self.assertEqual(entry, potential.POTENTIAL_NODE + "点击刷新")
            self.assertIsNotNone(observers[potential.POTENTIAL_NODE + "确认刷新"](context, "first"))
            return SUCCEEDED

        with patch.object(Interactor, "run_observed_task", side_effect=pipeline) as run:
            self.assertTrue(callback.run(self.context, None))
            self.assertTrue(callback.run(self.context, None))
            run.assert_called_once()
        self.assertEqual((tracker.state.coins, self.data.refresh_count), (1190, 3))
        self.assertIs(pending.restored_offer(tracker), self.data)
        self.assertIsNone(pending.restored_offer(SimpleNamespace(state=tracker.state)))
        runtime.stop_model.assert_not_called()

        for recaptured_coin, layout_complete, retry, intervening_debit in (
                (1230, True, True, False), (1190, True, False, False),
                (1190, False, False, False), (1230, False, False, True)):
            with self.subTest(recaptured_coin=recaptured_coin, layout_complete=layout_complete):
                self.setUp()
                self.states["after_three_seconds"] = dict(coin=recaptured_coin, rarities=[])
                self.states["new"] = dict(coin=1190, rarities=["common"] if layout_complete else [])

                def replay(context, entry, observers, **kwargs):

                    def observe(node, frame):
                        return observers[potential.POTENTIAL_NODE + node](context, frame)

                    self.assertIsNone(observe("确认刷新", "first"))
                    self.assertIsNotNone(observe("刷新补点等待", "first"))
                    if intervening_debit:
                        self.assertIsNone(observe("确认刷新", "new"))
                    self.assertIsNone(observe("确认刷新", "after_three_seconds"))
                    self.assertEqual(observe("刷新补点", "after_three_seconds"),
                                     self.screen._recognize.return_value[0].box if retry else None)
                    observe("确认刷新", "new")
                    self.assertIsNone(observe("刷新补点", "first"))
                    return SUCCEEDED

                with patch.object(Interactor, "run_observed_task", side_effect=replay):
                    self.assertEqual(self.handler.refresh(), layout_complete)
                self.assertEqual(self.data.current_coin, 1190)
                self.assertEqual(self.data.refresh_count, 3 if layout_complete else 2)


class TowerNeuralPotentialTakeTests(unittest.TestCase):
    def test_take_confirms_two_frames_of_changed_titles_or_levels(self):
        tracker = tracker_at_quiz()
        cards = [row for row in tracker.catalogue.values() if row["role"] == 1 and row["rarity_class"] == "common"][:3]
        titles = tuple(row[tracker.name_index.name_field] for row in cards)
        levels = ((0, 1), (1, 2), (2, 3))
        original = titles, levels, True
        layouts = PotentialLayouts()
        slot = {layout.general_potential_roi[0]: i for i, layout in enumerate(layouts[3])}
        screen = Mock(context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
        screen.get_select_button.side_effect = lambda: [[208, 582, 177, 50]] if screen.image[2] else []
        screen.check_core_potential.return_value = False
        screen.get_rarity_anchors.side_effect = lambda: [
            ("common", [x, 221 if i == 0 and screen.image[2] else 256, 287, 128])
            for i, x in enumerate((154, 498, 842))] if screen.image[0] else []
        screen.get_potential_name.side_effect = lambda roi: screen.image[0][slot[roi[0]]]
        screen.get_potential_level.side_effect = lambda roi: screen.image[1][slot[roi[0]]]
        signature = tuple((row["identity"], 1, "common", *level) for row, level in zip(cards, levels))
        pending = potential_take.PendingPotentialTake(SimpleNamespace(index=0, name=titles[0]), 35, layouts,
                                                      tracker, signature, evidence={})

        with patch.object(potential_take, "outside_potential_page", return_value=None):
            for changed, transient in (
                ((("丁", *titles[1:]), levels), (("戊", *titles[1:]), levels)),
                ((titles, ((0, 1), (2, 3), (2, 3))), (titles, ((0, 1), (1, 3), (2, 3))))):
                with self.subTest(changed=changed):
                    new_page = (*changed, True)

                    confirm = Mock(side_effect=lambda observe: observe())

                    def replay(context, entry, observers, **kwargs):

                        def observe(node, frame):
                            return observers[potential.POTENTIAL_NODE + node](context, frame)

                        self.assertEqual(entry, potential.POTENTIAL_NODE + "选中")
                        self.assertIsNotNone(observe("确认选中", original))
                        self.assertIsNotNone(observe("确认选中", original))
                        confirm.assert_called_once()
                        self.assertIsNotNone(observe("拿走", original))
                        for frame in ((*transient, True), new_page, original):
                            self.assertIsNone(observe("确认拿走", frame))
                        self.assertIsNotNone(observe("拿走补点等待", original))
                        self.assertIsNone(observe("确认拿走", (*changed, False)))
                        self.assertIsNone(observe("拿走补点", new_page))
                        self.assertIsNotNone(observe("确认拿走", new_page))
                        return SUCCEEDED

                    with patch.object(Interactor, "run_observed_task", side_effect=replay):
                        self.assertTrue(potential_take.finish_potential_take(screen, pending, confirm_selection=confirm))
                    self.assertEqual(pending.evidence["take_confirmation"], "potential_cards_changed")

            def same_cards_after_departure(context, entry, observers, **kwargs):
                def observe(node, frame):
                    return observers[potential.POTENTIAL_NODE + node](context, frame)

                self.assertIsNotNone(observe("拿走", original))
                self.assertIsNotNone(observe("拿走补点等待", original))
                for _ in range(2):
                    self.assertIsNone(observe("确认拿走", ((), (), False)))
                self.assertIsNone(observe("拿走补点", original))
                self.assertIsNone(observe("确认拿走", original))
                self.assertIsNotNone(observe("确认拿走", original))
                return SUCCEEDED

            with patch.object(Interactor, "run_observed_task", side_effect=same_cards_after_departure):
                self.assertTrue(potential_take.finish_potential_take(screen, pending,
                    confirm_selection=lambda observe: observe()))
            self.assertEqual(pending.evidence["take_confirmation"], "potential_page_reappeared")

    def test_take_uses_accepted_slots_when_a_rarity_marker_is_missing(self):
        tracker = tracker_at_quiz()
        cards = [row for row in tracker.catalogue.values() if row["role"] == 1]
        common = next(row for row in cards if row["rarity_class"] == "common")
        rares = [row for row in cards if row["rarity_class"] == "rare"][:2]
        cards = [common, *rares]
        layouts = PotentialLayouts()
        target = Potential(layouts[3][1], index=1, rarity="rare")
        signature = tuple((row["identity"], 1, row["rarity_class"], 0, 1) for row in cards)
        pending = potential_take.PendingPotentialTake(target, 35, layouts, tracker, signature)
        screen = Mock(context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
        screen.check_core_potential.return_value = False
        screen.get_rarity_anchors.side_effect = lambda: NeuralPotentialInteractor.get_rarity_anchors(screen)
        titles = {layout.general_potential_roi[0]: row[tracker.name_index.name_field]
                  for page_layout, page_cards in ((layouts[3], cards), (layouts[2], rares))
                  for layout, row in zip(page_layout, page_cards)}
        screen.get_potential_name.side_effect = lambda roi: titles[roi[0]]
        def level(roi):
            if screen.image == "changed_level" and roi[0] == target.general_potential_level_roi[0]:
                return 1, 2
            return 0, 1

        screen.get_potential_level.side_effect = level
        buttons = [[224, 594, 163, 39], [579, 594, 163, 39]]
        screen.get_select_button.side_effect = lambda: [buttons[int(screen.image == "selected")]]

        def recognize(node):
            if screen.image == "next":
                if "稀有" in node:
                    return [SimpleNamespace(box=[x, y, 287, 127]) for x, y in ((324, 220), (668, 255))]
                return []
            tops = (257, 220, 255) if screen.image == "selected" else (222, 255, 255)
            return [SimpleNamespace(box=[x, y, 287, 128])
                    for i, (x, y) in enumerate(zip((166, 517, 858), tops))
                    if i != missing and ("普通" in node) == (i == 0)]

        screen._recognize.side_effect = recognize
        for missing in range(3):
            with self.subTest(missing=missing):
                def replay(context, entry, observers, **kwargs):
                    def observe(node, frame):
                        return observers[potential.POTENTIAL_NODE + node](context, frame)

                    for node in ("点击选中", "选中补点等待", "选中补点"):
                        self.assertEqual(observe(node, "unselected"), target.general_potential_name_roi)
                        self.assertIsNone(observe(node, "changed_level"))
                    self.assertIsNotNone(observe("确认选中", "selected"))
                    self.assertEqual(observe("拿走", "selected"), buttons[1])
                    for _ in range(2):
                        self.assertIsNone(observe("确认拿走", "selected"))
                    self.assertEqual(observe("拿走补点等待", "selected"), buttons[1])
                    self.assertEqual(observe("拿走补点", "selected"), buttons[1])
                    self.assertIsNone(observe("确认拿走", "next"))
                    self.assertIsNotNone(observe("确认拿走", "next"))
                    return SUCCEEDED

                with patch.object(Interactor, "run_observed_task", side_effect=replay):
                    self.assertTrue(potential_take.finish_potential_take(screen, pending,
                        confirm_selection=lambda observe: observe()))
                self.assertEqual(pending.evidence["take_confirmation"], "potential_cards_changed")

    def test_selection_records_the_single_accepted_read(self):
        earlier = {"record_id": "previous"}
        accepted = {"record_id": "selected-frame"}
        outer = ReadEvidence("potential_take", recognitions=[earlier])
        selection = ReadEvidence("selection_result")
        collector = Mock(rewards=SimpleNamespace(operation_links=lambda _: (None, None)),
                         stock_scan_id=None, enabled=True, run_confirmed=True)
        collector.session.action_scope.side_effect = lambda **_: nullcontext()
        collector.reads = SimpleNamespace(current=outer, capture=lambda *args, **kwargs: nullcontext(selection))
        pending = SimpleNamespace(offer_id="offer", potential=SimpleNamespace(index=1),
            data=SimpleNamespace(params=SimpleNamespace(potential_source="default"), current_coin=40))
        missed = Mock(return_value=False)
        self.assertFalse(record_potential_selection(collector, pending, missed))
        missed.assert_called_once()
        collector.emit.assert_not_called()

        def recognize():
            outer.recognitions.append(accepted)
            return True

        observe = Mock(side_effect=recognize)
        self.assertTrue(record_potential_selection(collector, pending, observe))
        observe.assert_called_once()
        self.assertEqual(outer.recognitions, [earlier, accepted])
        self.assertEqual(selection.recognitions, [accepted])
        before, after = collector.emit.call_args_list
        self.assertEqual((before.args, after.args), (("selection_result_attempt",), ("selection_result",)))
        self.assertEqual(after.kwargs["selected_candidate_index"], pending.potential.index)
        collector.cache_selection.assert_called_once_with(pending.potential, "offer", after.kwargs["operation_id"])


if __name__ == "__main__":
    unittest.main()
