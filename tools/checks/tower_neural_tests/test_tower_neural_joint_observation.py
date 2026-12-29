"""Public note rules and observations consumed by the joint model."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import note_page_reader, note_requirements, note_setup_reader, pages, ui_flow
from custom.climb_tower_neural.note_catalog import note_ids
from custom.climb_tower_neural.note_ledger import NoteLedger
from custom.climb_tower_neural.note_ocr import _white_glyph_image, numeric_values
from custom.climb_tower_neural.note_interval import NoteEffect, NoteEventChoice
from custom.climb_tower_neural.note_setup_reader import _classify_requirements, read_bag_requirements
from custom.climb_tower_neural.note_bag import BagInventoryRead, _inventory_observation, _returned_page
from custom.climb_tower_neural.note_decision import NoteDecisionInventory
from custom.climb_tower_neural.note_runtime import NoteRuntime


IDS = note_ids()
SPEND = NoteEffect("spend", "random", None, 1, (1, 1))


class JointObservationTests(unittest.TestCase):
    def test_only_the_pages_that_can_be_there_are_recognized(self):
        context = SimpleNamespace(run_recognition=Mock(return_value=None))
        self.assertIsNone(pages.classify(context, None, {"shop", "shop_main"}))
        self.assertFalse(_returned_page(context, None, "event"))
        self.assertEqual([call.args[0] for call in context.run_recognition.call_args_list],
                         [pages.PAGES[page] for page in ("shop", "shop_main", "event")])

    def test_an_opening_offer_is_not_taken_for_the_field_behind_it(self):
        visible = {pages.PAGES["potential"], pages.PAGES["field"]}
        context = SimpleNamespace(run_recognition=lambda node, _: SimpleNamespace(hit=node in visible))
        self.assertEqual(pages.classify(context, None, pages.TOWER_PAGES), "potential")

    def test_bag_reuses_only_positions_and_searches_again_for_new_fractions(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        image = np.full((720, 1280, 3), (0, 0, 255), np.uint8)
        first = dict(melody="melody_of_ignis", box=[405, 392, 17, 17])
        second = dict(melody="melody_of_pummel", box=[476, 392, 17, 17])
        opening = dict(first, kind="requirement", box=[405, 388, 69, 25], current=1, required=5)
        card = dict(slot=1, group_id=None, requirements_complete=True, requirements=[opening])
        for hits in ([first], [first, second]):
            readings = [dict(text=text, score=1., box=[421 + i * 71, 388, 50, 25])
                        for i, text in enumerate(["7/10", "2/15"][:len(hits)])]
            with patch.object(note_requirements, "read_text", return_value=readings), \
                    patch.object(note_requirements, "find_icons", side_effect=[[first], hits]) as find, \
                    patch.object(note_requirements, "read_number_crop", side_effect=[[r] for r in readings]):
                rows = read_bag_requirements(context, image, [card])
            self.assertEqual(find.call_args_list[0].kwargs["melodies"], (first["melody"],))
            self.assertEqual([(r["current"], r["required"]) for r in rows], [(7, 10), (2, 15)][:len(hits)])

    def test_empty_duplicate_does_not_veto_a_known_inventory_or_hide_a_conflict(self):
        melody = "melody_of_aqua"
        requirement = dict(melody=melody, current=None, required=10)
        for count, other, complete in [(69, None, True), (0, None, True), (None, None, False), (69, 68, False)]:
            bar = dict(bar_present=True, readings=[dict(melody=melody, current=count)])
            merged = _inventory_observation([], [melody], [requirement, dict(requirement, current=other)], bar)
            self.assertEqual(merged["complete"], complete)
            self.assertEqual(merged["counts"][melody], count if complete else None)
            self.assertEqual(merged["conflicts"], [melody] if other == 68 else [])

    def test_note_target_leaves_the_held_count_readable(self):
        read = [numeric_values([dict(text=text, score=1.)]) for text in ("8", "6/30", "27/75", "9140", "130")]
        self.assertEqual(read, [{8}, {6}, {27}, set(), set()])
        image = np.zeros((24, 50, 3), np.uint8)
        image[4:16, 6:14], image[4:16, 20:28] = (106, 77, 247), 255  # A count below its target is red.
        self.assertEqual(_white_glyph_image(image, (0, 0, 50, 24)).shape[1], (28 - 6 + 8) * 3)

    def test_unread_duplicate_supply_row_does_not_hide_the_read_one(self):
        icons = [dict(melody="melody_of_terra", box=[1000, y, 30, 30], score=.9) for y in (200, 260)]
        for second, expected in ((None, (18, True)), (19, (None, False))):
            counts = [(count, [], (0, 0, 1, 1)) for count in (18, second)]
            with patch.object(note_setup_reader, "find_icons", return_value=icons), \
                    patch.object(note_setup_reader, "_read_supply_count", side_effect=counts):
                setup = note_setup_reader.read_setup(None, np.zeros((720, 1280, 3), np.uint8))
            self.assertEqual((setup["starting_supply"]["melody_of_terra"], setup["supply_complete"]), expected)

    def test_confirmed_route_books_every_battle_it_has_passed(self):
        notes, _ = self.make_note_runtime()
        notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        notes.ledger.closed_battle_count = 4
        self.assertTrue(notes.observe_natural_battle(6, floor=8, source_basis="observed_natural_reward_route"))
        self.assertEqual([source.floor for source in notes.ledger._pending.sources], [7, 8])

    def test_potential_uses_the_return_frame_even_when_inventory_was_unreadable(self):
        notes = Mock()
        notes.prepare_menu_boundary.return_value = (None, False)
        notes.needs_decision_inventory.return_value = True
        notes.defer_decision_inventory.return_value = False
        decisions = NoteDecisionInventory(notes, Mock())
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for frame in (object(), None):
            result = BagInventoryRead(None, frame)
            with patch.object(decisions, "_read_full_inventory", return_value=result) as read:
                ready, image = decisions.prepare_potential_reward(context, object())
                read.assert_called_once_with(context, None, source_page="potential")
                self.assertIs(ready, frame is not None)
                self.assertIs(image, frame)

    def test_reward_results_keep_independent_inventory_boundaries(self):
        with self.subTest("opening supplies"):
            self.check_opening_supply()
        for second_on_result_page in (True, False):
            with self.subTest(second_on_result_page=second_on_result_page):
                self.check_consecutive_battle_rewards(second_on_result_page)
        for event_result in ("separate", "unseen", "already_mixed"):
            with self.subTest(event_result=event_result):
                self.check_event_reward_boundary(event_result)
        with self.subTest("bag read separates an unclicked event"):
            self.check_pre_click_event_boundary()
        with self.subTest("same-revision stock cannot separate an unclicked event"):
            self.check_pre_click_event_refusal()
        with self.subTest("event stops before a click is confirmed"):
            self.check_stopped_event_boundary()
        with self.subTest("battle followed directly by an event"):
            self.check_late_battle_floor_confirmation()

    def make_note_runtime(self):
        collector = Mock(enabled=True)
        collector.note_observation = collector.emit
        notes = NoteRuntime(SimpleNamespace(collector=collector, logger=Mock(), tracker=None, joint=Mock()))
        notes.ledger = NoteLedger()
        notes.runtime.note_decisions = NoteDecisionInventory(notes, notes.runtime.logger)
        return notes, collector

    def event_after_reward(self):
        notes, _ = self.make_note_runtime()
        notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        notes.ledger.begin_battle("battle_1", floor=1)
        counts = dict.fromkeys(notes.visible_melodies, 0)
        counts["melody_of_pummel"] = 3
        notes.observe_result(dict(counts=counts, complete=True, bar_present=True))
        self.assertTrue(notes.runtime.note_decisions.finish_result(None))
        self.assertTrue(notes.ledger.reward_closed)
        return notes, notes.runtime.note_decisions, counts

    def test_settled_inventory_carries_through_event_and_potential(self):
        notes, decisions, counts = self.event_after_reward()
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        frame = object()
        with patch.object(decisions, "_read_bar") as bar, patch.object(decisions, "_read_full_inventory") as bag:
            self.assertEqual(decisions.prepare_decision_inventory(context, frame, "event"), (True, frame))
            notes.before_event("event_2", NoteEventChoice(model_event_id=122), floor=2)
            notes.confirm_event_choice()
            self.assertEqual(decisions.prepare_potential_reward(context, frame, event_reward=True), (True, frame))
            bar.assert_not_called()
            bag.assert_not_called()
        self.assertIsNone(notes.ledger.pending_source)
        self.assertEqual(notes.inventory_counts()["melody_of_pummel"], counts["melody_of_pummel"])

    def test_event_recovers_an_incomplete_battle_reward(self):
        notes, _ = self.make_note_runtime()
        decisions = notes.runtime.note_decisions
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        notes.ledger.begin_battle("battle_1", floor=1)
        counts = dict.fromkeys(notes.visible_melodies, 0)
        notes.observe_result(dict(counts=dict(counts, melody_of_pummel=None), complete=False, bar_present=True))
        with patch.object(decisions, "_read_full_inventory", return_value=BagInventoryRead(None, object())):
            decisions.finish_result(context)
        self.assertEqual(notes.ledger.pending_source, "battle")
        frame = object()
        read = BagInventoryRead(dict(counts=dict(counts, melody_of_pummel=3), complete=True), object())
        with patch.object(decisions, "_read_bar", return_value=dict(bar_present=False)) as bar, patch.object(
                decisions, "_read_full_inventory", return_value=read) as bag:
            self.assertEqual(decisions.prepare_decision_inventory(context, frame, "event"), (True, read.returned_frame))
            bar.assert_called_once_with(context, frame, "event")
            bag.assert_called_once()
        self.assertIsNone(notes.ledger.pending_source)
        self.assertEqual(notes.inventory_counts()["melody_of_pummel"], 3)

    def test_consecutive_events_read_the_second_bar_before_opening_the_bag(self):
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for visible in (True, False):
            with self.subTest(visible=visible):
                notes, decisions, counts = self.event_after_reward()
                effect = NoteEffect("gain", "random", None, 5, (1, 1))
                notes.before_event("event_2", NoteEventChoice(effect=effect), floor=2)
                notes.confirm_event_choice()
                after = dict(counts=dict(counts, melody_of_pummel=8), scope_melodies=notes.visible_melodies,
                             complete=True, bar_present=True)
                frame = object()
                observed = after if visible else dict(bar_present=False)
                with patch.object(decisions, "_read_bar", return_value=observed) as bar, patch.object(
                        decisions, "_read_full_inventory", return_value=BagInventoryRead(after, object())) as bag:
                    decisions.prepare_decision_inventory(context, frame, "event")
                    bar.assert_called_once_with(context, frame, "event")
                    self.assertEqual(bag.call_count, 0 if visible else 1)
                self.assertIsNone(notes.ledger.pending_source)
                self.assertEqual(notes.inventory_counts()["melody_of_pummel"], 8)

    def test_missing_reward_frame_rereads_only_on_the_original_page(self):
        notes, collector = self.make_note_runtime()
        notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        context = Mock(tasker=SimpleNamespace(stopping=False))
        context.run_recognition.side_effect = [None, SimpleNamespace(hit=True)]
        frame = np.zeros((720, 1280, 3), np.uint8)
        counts = dict.fromkeys(notes.visible_melodies, 1)

        def reread(ctx, entry, observe):
            self.assertIsNone(observe(ctx, frame))
            return observe(ctx, frame)

        with patch.object(ui_flow, "observe_frame", side_effect=reread), patch.object(
                note_page_reader, "read_inventory", return_value=dict(counts=counts, complete=True, bar_present=True)) as read:
            notes.runtime.note_decisions.observe_result(context, None)
            read.assert_called_once()
        revision = notes.inventory.revision
        self.assertEqual(revision, 1)
        with patch.object(ui_flow, "observe_frame", return_value=None):
            notes.runtime.note_decisions.observe_result(context, None)
        self.assertEqual(notes.inventory.revision, revision)
        self.assertEqual(collector.emit.call_args.args, ("note_inventory_skipped",))

    def test_payment_records_keep_the_read_before_carried_stock(self):
        notes, collector = self.make_note_runtime()
        extra = "melody_of_ignis"
        notes.ledger.begin_run(dict(counts={extra: 4}, complete=True), "水风")
        notes.before_event("payment", NoteEventChoice(effect=SPEND), floor=2)
        notes.publish_inventory(dict(counts=dict.fromkeys(notes.visible_melodies, 0)), page="event")
        notes.prepare_event_payment()
        read, carried = [c.kwargs for c in collector.emit.call_args_list if c.args == ("note_source_baseline_updated",)]
        self.assertIsNone(read["before"][extra])
        self.assertEqual(carried["before"][extra], 4)
        self.assertEqual(carried["before_carried_sources"][extra]["page"], "initial_supply")

    def test_only_empty_icons_outside_a_complete_concerto_are_skipped(self):
        rows = [dict(melody="melody_of_" + name, current=0, required=15)
                for name in ("ignis", "skill", "burst")]
        extra = dict(melody="melody_of_terra", current=None, required=None)
        for group, needs, value in ((None, rows, None), (40402, rows[:2], None), (40402, rows, 0)):
            icon = dict(extra, current=value)
            _classify_requirements([*needs, icon], group, level=0)
            self.assertNotIn("kind", icon)
        _classify_requirements([*rows, extra], 40402, level=0)
        self.assertEqual(extra["kind"], "skipped")

    def test_menu_recovers_battle_before_next_source_and_rechecks_spent_extras(self):
        aqua = "melody_of_aqua"
        for spend in (False, True):
            ledger = NoteLedger()
            ledger.begin_run(dict(counts={aqua: 7}, complete=True), "光土")
            ledger.begin_event("e", NoteEventChoice(effect=SPEND if spend else None))
            if spend:
                ledger.prepare_spend_baseline()
            ledger.confirm_event_choice()
            ledger.begin_battle("b", floor=3, natural=True)
            request = ledger.prepare_menu_boundary("shop")[0]
            self.assertEqual(aqua in request.scope, spend)
            counts = dict.fromkeys(request.scope, 0)
            counts["melody_of_burst"] = 3
            if spend:
                counts[aqua] = 6
            ledger.observe(dict(counts=counts, scope_melodies=request.scope), page="bag_skill")
            closed, _ = ledger.begin_battle("next", floor=4, natural=True)
            self.assertTrue(closed.change.complete)
            self.assertEqual(closed.change.delta[aqua], -1 if spend else 0)
            self.assertEqual(closed.carried, {} if spend else {aqua: 7})
            self.assertEqual((ledger.closed_battle_count, ledger.pending_battle_count()), (1, 1))

    def check_opening_supply(self):
        notes, collector = self.make_note_runtime()
        ledger = notes.ledger
        aqua = "melody_of_aqua"
        ledger.begin_run(dict(counts={aqua: 7}, complete=True), "光土")
        ledger.begin_battle("battle_1", floor=1, opening_included=True)
        counts = dict.fromkeys(ledger.inventory.visible_melodies, 0)
        counts["melody_of_pummel"] = 3
        ledger.inventory.stage_read(dict(complete=True, counts=counts))
        ledger.observe(dict(counts=dict(counts, melody_of_pummel=None)), page="result")
        with patch.object(notes.runtime.note_decisions, "_read_full_inventory", return_value=BagInventoryRead(None, Mock())) as read:
            self.assertEqual(notes.runtime.note_decisions._read_boundary(None, notes.battle_inventory_boundary("stable_battle_reward")), (True, True))
            self.assertEqual((ledger.reward_closed, ledger.closed_battle_count), (False, 0))
            ledger.observe(dict(counts=counts), page="result")
            self.assertEqual(notes.runtime.note_decisions._read_boundary(None, notes.battle_inventory_boundary("stable_battle_reward")), (True, False))
            read.assert_called_once()
        self.assertEqual((ledger.reward_closed, ledger.pending_source, ledger.closed_battle_count), (True, None, 1))
        delta, = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        self.assertEqual((delta["after_carried_from_supply"], delta["after"][aqua], delta["total"]), ({aqua: 7}, 7, 3))
        self.assertIsNone(ledger.inventory.snapshot["counts"][aqua])

    def check_consecutive_battle_rewards(self, second_on_result_page):
        notes, collector = self.make_note_runtime()
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.closed_battle_count = 4  # Natural battles 1, 3, 4 and 6 already settled.
        ledger.reward_closed = True
        notes.floor = 6
        counts = dict.fromkeys(ledger.inventory.visible_melodies, 0)
        before_next_offer = dict(counts, melody_of_pummel=3)
        after_second_battle = dict(before_next_offer, melody_of_burst=9)
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        frame = np.zeros((720, 1280, 3), np.uint8)

        def capture(counts):
            read = dict(counts=counts, complete=True, bar_present=True)
            with patch.object(note_page_reader, "read_inventory", return_value=read):
                notes.observe_result(notes.runtime.note_decisions._read_bar(context, frame, "result"))
            self.assertTrue(notes.runtime.note_decisions.finish_result(context))

        with patch.object(ui_flow, "observe_frame") as retry, patch.object(
                notes.runtime.note_decisions, "_read_full_inventory", return_value=BagInventoryRead(
                    dict(counts=after_second_battle, complete=True), Mock())) as bag:
            capture(before_next_offer)
            self.assertEqual((ledger.pending_source, ledger.closed_battle_count), (None, 5))
            capture(before_next_offer)
            self.assertEqual(ledger.closed_battle_count, 5)

            if second_on_result_page:
                capture(after_second_battle)
            needs_inventory = notes.observe_natural_battle(6, floor=8,
                source_basis="observed_natural_reward_route")
            self.assertEqual(needs_inventory, not second_on_result_page)
            if needs_inventory:
                notes.runtime.note_decisions._read_boundary(
                    context, notes.battle_inventory_boundary("stable_natural_potential"))
                bag.assert_called_once()
            else:
                bag.assert_not_called()

            capture(after_second_battle)
            retry.assert_not_called()
        self.assertEqual((ledger.pending_source, ledger.closed_battle_count), (None, 6))
        notes.confirm_battle_route(6)
        first, second = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        confirmed = {call.kwargs["operation_id"]: call.kwargs["floor"] for call in collector.emit.call_args_list
                     if call.args == ("note_source_floor_confirmed",)}
        self.assertEqual([first["total"], second["total"]], [3, 9])
        self.assertIn(first["floor"], (None, 7))
        self.assertIn(second["floor"], (None, 8))
        self.assertEqual([confirmed.get(row["operation_id"], row["floor"]) for row in (first, second)], [7, 8])
        self.assertTrue(first.get("independently_observed", True))
        self.assertTrue(second.get("independently_observed", True))
        self.assertEqual(first["after"]["melody_of_pummel"], second["before"]["melody_of_pummel"])

    def check_event_reward_boundary(self, event_result):
        notes, collector = self.make_note_runtime()
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.closed_battle_count = 6
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        effect = NoteEffect("gain", "random", None, 5, (1, 1))
        counts = dict.fromkeys(ledger.inventory.visible_melodies, 0)
        event_counts = dict(counts, melody_of_burst=3, melody_of_focus=1, melody_of_lux=1)
        battle_counts = dict(event_counts, melody_of_ultimate=3)

        def capture(counts):
            notes.observe_result(dict(counts=counts, complete=True, bar_present=True))
            self.assertTrue(notes.runtime.note_decisions.finish_result(context))

        notes.before_event("event_9", NoteEventChoice(effect=effect, option_id=10708, model_event_id=107,
                                                      floor_candidates=(9,)), floor=9)
        notes.confirm_event_choice(result_after_click=event_result != "unseen")
        with patch.object(notes.runtime.note_decisions, "_read_full_inventory") as bag:
            if event_result == "separate":
                capture(event_counts)
                self.assertIsNone(ledger.pending_source)
                capture(event_counts)
                self.assertEqual(ledger.closed_battle_count, 6)
            elif event_result == "already_mixed":
                capture(battle_counts)
                self.assertEqual(ledger.pending_source, "event")
            self.assertTrue(notes.observe_natural_battle(7, floor=10,
                source_basis="observed_natural_reward_route"))
            capture(battle_counts)
            bag.assert_not_called()
        self.assertEqual((ledger.pending_source, ledger.closed_battle_count), (None, 7))
        deltas = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        if event_result == "separate":
            self.assertEqual([(row["source_type"], row["floor"], row["total"]) for row in deltas],
                             [("event", 9, 5), ("battle", 10, 3)])
            self.assertEqual(deltas[0]["after"], deltas[1]["before"])
        else:
            interval, = deltas
            self.assertEqual((interval["source_type"], interval["total"]), ("combined_interval", 8))
            self.assertEqual([source["source_type"] for source in interval["mixed_sources"]],
                             ["event", "battle"])

    def check_pre_click_event_boundary(self):
        notes, collector = self.make_note_runtime()
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.begin_event("event_2", NoteEventChoice(floor_candidates=(2,)))
        notes.confirm_event_choice()
        ledger.begin_battle("battle_3", floor=3)
        ledger.begin_event("event_3", NoteEventChoice(floor_candidates=(3,), effect=SPEND))

        scope = ledger.inventory.visible_melodies
        observation = dict(counts=dict.fromkeys(scope, 0), scope_melodies=list(scope), complete=True)
        with patch.object(notes.runtime.note_decisions, "_read_full_inventory", return_value=BagInventoryRead(observation, Mock())) as read:
            self.assertEqual(notes.runtime.note_decisions.prepare_event_inventory(None), (True, True))
            read.assert_called_once()

        delta, = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        self.assertEqual([row["operation_id"] for row in delta["mixed_sources"]], ["event_2", "battle_3"])
        self.assertEqual(delta["event_components"], delta["mixed_sources"][:1])
        self.assertEqual(delta["event_floor_candidates"], [2])
        self.assertEqual(delta["event_click_inventory_revision"], 0)
        self.assertEqual(ledger.pending_operation_id, "event_3")

    def check_pre_click_event_refusal(self):
        notes, collector = self.make_note_runtime()
        model_intervals = []
        notes.runtime.joint = SimpleNamespace(observe_interval=model_intervals.append)
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.begin_battle("battle_1", floor=1, source_basis="natural_reward_result")
        ledger.begin_event("event_2", NoteEventChoice(effect=SPEND))
        pending = ledger.pending_operation_id

        self.assertEqual(notes.runtime.note_decisions.prepare_event_inventory(None), (True, False))
        self.assertEqual(ledger.pending_operation_id, pending)
        self.assertEqual(ledger.closed_battle_count, 0)
        self.assertEqual(model_intervals, [])
        self.assertNotIn("note_delta", [call.args[0] for call in collector.emit.call_args_list])

        ledger.observe(dict(counts=dict.fromkeys(ledger.inventory.visible_melodies, 0)), page="event")
        self.assertEqual(notes.runtime.note_decisions.prepare_event_inventory(None), (True, False))
        delta, = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        self.assertEqual((delta["operation_id"], delta["reason"]),
                         ("battle_1", "next_event_menu_observation"))
        closed, = model_intervals
        self.assertEqual([source.operation_id for source in closed.sources], ["battle_1"])
        self.assertEqual(closed.before_counts, delta["before"])
        self.assertEqual(closed.after_counts, delta["after"])
        self.assertEqual(ledger.pending_operation_id, "event_2")

    def check_stopped_event_boundary(self):
        notes, collector = self.make_note_runtime()
        intervals = []
        notes.runtime.joint = SimpleNamespace(observe_interval=intervals.append)
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.begin_event("event_2", NoteEventChoice(), floor=2)
        notes.confirm_event_choice(event_id="event_2")
        ledger.begin_event("event_3", NoteEventChoice(floor_candidates=(3,)))
        notes.finish("event_transition_unconfirmed", final=True)

        interval, = intervals
        self.assertEqual([source.operation_id for source in interval.history_sources], ["event_2"])
        delta, = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        self.assertFalse(delta["complete"])
        self.assertIn("event_click_unconfirmed", delta["issues"])
        confirmed, attempted = delta["event_components"]
        self.assertEqual(confirmed["source_basis"], "confirmed_event_choice")
        self.assertEqual(attempted["source_basis"], "event_choice_unconfirmed")
        self.assertFalse(attempted["analysis_eligible"])
        self.assertFalse(attempted["probability_eligible"])

    def check_late_battle_floor_confirmation(self):
        notes, collector = self.make_note_runtime()
        ledger = notes.ledger
        ledger.begin_run(dict(counts={}, complete=True), "光土")
        ledger.closed_battle_count = 9  # Floor 13 is the last confirmed battle.
        ledger.reward_closed = True
        notes.floor = 13
        counts = dict(dict.fromkeys(ledger.inventory.visible_melodies, 0), melody_of_pummel=3)
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        notes.observe_result(dict(counts=counts, complete=True, bar_present=True))
        self.assertTrue(notes.runtime.note_decisions.finish_result(context))
        delta, = [call.kwargs for call in collector.emit.call_args_list if call.args == ("note_delta",)]
        self.assertIsNone(delta["floor"])
        notes.confirm_battle_route(9)
        notes.confirm_battle_route(10)
        notes.confirm_battle_route(10)
        confirmation, = [call.kwargs for call in collector.emit.call_args_list
                         if call.args == ("note_source_floor_confirmed",)]
        self.assertEqual((confirmation["operation_id"], confirmation["floor"], confirmation["floor_source"]),
                         (delta["operation_id"], 14, "confirmed_battle_route"))

    def test_event_indices_match_the_shipped_outcomes(self):
        from custom.climb_tower_neural.critic.environment import sim
        from custom.climb_tower_neural.joint._features import EVENT_IDS
        from custom.climb_tower_neural.joint.inputs import encode_options
        from custom.climb_tower_neural.event_rules import note_descriptor
        from custom.climb_tower_neural.paths import MODULE_ROOT
        import json

        plans = [(sim.Action("EVENT_OPTION", oid), ()) for oid in (10502, 12002)]
        indices = encode_options(SimpleNamespace(full_stock=()), plans)["event"]
        self.assertEqual([EVENT_IDS[i] for i in indices], [10502, 12002])
        model = json.loads((MODULE_ROOT / "model.json").read_text(encoding="utf-8"))
        with np.load(MODULE_ROOT / model["checkpoint"]) as weights:
            gamble, notes = weights["net.outcomes"][indices]
        self.assertAlmostEqual(gamble[5] * 500, (650 * 200 - 200 * 189) / 389, places=4)
        effect = note_descriptor(12002)
        n, d = effect["probability"]
        self.assertAlmostEqual(notes[3] * 10, effect["count"] * n / d)


if __name__ == "__main__":
    unittest.main()
