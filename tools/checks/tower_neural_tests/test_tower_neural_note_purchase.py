"""Confirm the real note transaction across a nested result callback."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tower_temp_directory import TowerTempDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))

from custom.climb_tower_neural import agent_callbacks, research_database, shop
from custom.climb_tower_neural.agent_callbacks import NoteContinue, NoteFinishResult
from custom.climb_tower_neural.maa_hook import ValueModelRuntime
from custom.climb_tower_neural.note_bag import BagInventoryRead
from custom.climb_tower_neural.note_decision import NoteDecisionInventory
from custom.climb_tower_neural.note_ledger import NoteLedger
from custom.climb_tower_neural.note_runtime import NoteRuntime
from custom.climb_tower_neural.joint.adapter import prepare_shop
from custom.climb_tower_neural.sampling_data import SamplingCollector
from custom.climb_tower_neural.research_compaction import snapshot
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop_ui.context import Item
from custom.climb_tower_neural.shop_ui.purchase import NOTE_PURCHASE_NODE
from custom.climb_tower_neural.critic.environment import Action, sim
from tower_model_fixtures import initial_843
from custom.climb_tower.climb_tower_shop.context import ITEM_ROIS


class NotePurchaseTests(unittest.TestCase):
    def test_purchase_waits_for_result_and_checks_debit(self):
        goods = [Item(grid_num=slot, internal_name=name, quantity=5, price=90)
                 for slot, name in enumerate(("melody_of_luck", "melody_of_pummel"), 1)]
        session = RunSession()
        session.observe_shelf(goods, shop_visit_id="shop")
        menu = prepare_shop(initial_843(), [Action("BUY", index=item.grid_num, price=item.price) for item in goods],
            session.shelf_snapshot(), {"melody_of_pummel": 98, "melody_of_luck": 99},
            enhancement_cost=0)
        action, = [a for a in menu.actions if a.kind == "BUY_NOTE"]
        self.assertEqual((action.index, action.type), (2, 90011))
        discounted_action = Action("BUY_NOTE", index=6, type=90016, price=45)
        cases = (
            ("paid", action, "melody_of_pummel", 98, 100, 90, 7),
            ("wrong_debit", action, "melody_of_pummel", 98, 100, 89, 7),
            ("missing_wallet", action, "melody_of_pummel", 98, 100, None, 7),
            ("stopped_after_reward", action, "melody_of_pummel", 98, 100, None, 7),
            ("unchanged_wallet", action, "melody_of_pummel", 98, 100, 0, 7),
            ("paid_then_bag_recovers", action, "melody_of_pummel", 98, 100, 90, 7),
            ("discounted", discounted_action, "melody_of_skill", 34, 1216, 45, 20),
            ("paid_with_partial_hud", action, "melody_of_pummel", 98, 100, 90, 7),
        )
        nodes = json.loads((ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_shop.json")
                           .read_text(encoding="utf-8"))
        for case, action, melody, before, coins, debit, floor in cases:
            with self.subTest(case=case), TowerTempDirectory() as directory:
                succeeds = debit == action.price
                manual_stop = case == "stopped_after_reward"
                unread_until_later = case == "paid_then_bag_recovers"
                partial_hud = case == "paid_with_partial_hud"
                result_count = before if case == "unchanged_wallet" else before + 5
                session = RunSession()
                collector = SamplingCollector(directory, Mock(), session=session)
                collector.start_intent("start", session.prepare_run())
                session.begin_run()
                collector.confirm_start("entered")
                collector.context = lambda context: context
                note_intervals = []
                runtime = SimpleNamespace(session=session, collector=collector, requires_notes=True,
                    logger=Mock(), confirm_start=Mock(), requested=lambda _context: True,
                    ensure_tracker=lambda *_args: True, ui_logs=SimpleNamespace(scope=nullcontext),
                    policy_mode="model", pending_take=None, pending_potential_refresh=None,
                    tracker=SimpleNamespace(decision_route_ready=True,
                                            state=SimpleNamespace(restocks=0, floor=floor)),
                    joint=SimpleNamespace(observe_interval=note_intervals.append))
                runtime.stop_model = MethodType(ValueModelRuntime.stop_model, runtime)
                runtime.notes = NoteRuntime(runtime)
                runtime.note_decisions = NoteDecisionInventory(runtime.notes, runtime.logger)
                runtime.notes.ledger = NoteLedger()
                runtime.notes.accept_start_setup(dict(supply_complete=True))
                runtime.notes.ledger.begin_run(
                    dict(counts={melody: before}, readings=[dict(kind="total", melody=melody)],
                         conflicts=[], complete=True), "火暗", run_id=session.run_id)
                runtime.notes.in_shop, runtime.notes.floor = True, floor
                item = Item(grid_num=action.index, internal_name=melody, quantity=5, price=action.price)
                session.observe_shelf([Item(grid_num=1), item], shop_visit_id="shop")
                collector.record_wallet(session.observe_wallet(dict(coin=coins, coin_complete=True)))
                data = SimpleNamespace(current_coin=coins, refresh_remaining=0, current_enhancement_cost=60)
                result_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                    run_action=Mock(return_value=SimpleNamespace(success=True)))
                context.tasker.post_stop = lambda: setattr(context.tasker, "stopping", True)
                handler = SimpleNamespace(data=data,
                    interactor=SimpleNamespace(context=context, update_image=Mock(), image=result_frame,
                                               current_shop_page=lambda **_kwargs: "shopping"))
                result_node = "星塔_点击空白处关闭_agent"
                shelf_node = "星塔_节点_商店_确认处于购物界面_agent"
                result_box = [564, 641, 149, 20]

                def note_observation(count, *, complete=True):
                    scope = list(runtime.notes.ledger.visible_melodies)
                    counts = {**dict.fromkeys(scope, 0), melody: count}
                    return dict(counts=counts, complete=complete, bar_present=True, readings=[],
                                visible_melodies=scope, scope_melodies=scope, conflicts=[],
                                missing=[] if complete else [melody])

                def run_task(entry, override):
                    self.assertEqual(entry, NOTE_PURCHASE_NODE)
                    self.assertEqual(set(override), {NOTE_PURCHASE_NODE})
                    price = override[entry]["recognition"]["param"]["custom_recognition_param"]
                    self.assertEqual(price["roi"], ITEM_ROIS[item.grid_num - 1]["price_roi"])
                    confirmation, = nodes[entry]["next"]
                    result, = nodes[confirmation]["next"]
                    record, = nodes[result]["next"]
                    first_close, = nodes[record]["next"]
                    first_concerto, = nodes[first_close]["next"]
                    followup, shelf_check = nodes[first_concerto]["next"]
                    self.assertEqual(nodes[result]["recognition"]["param"]["all_of"], [result_node])
                    self.assertEqual(nodes[first_close]["action"]["type"], "Click")
                    self.assertEqual(nodes[first_concerto]["action"]["type"], "Click")
                    close = nodes[followup]
                    self.assertEqual(close["recognition"]["param"]["all_of"], [result_node])
                    self.assertEqual(close["action"]["type"], "Click")
                    self.assertEqual(close["next"], [followup, shelf_check])
                    self.assertEqual(nodes[shelf_check]["recognition"]["param"]["all_of"], [shelf_node])
                    self.assertEqual(nodes[shelf_check]["next"], [followup, shelf_node])
                    observation = (note_observation(None, complete=False) if unread_until_later
                                   else note_observation(result_count))
                    if partial_hud:
                        missing = next(key for key in observation["scope_melodies"] if key != melody)
                        observation["counts"][missing] = None
                        observation.update(complete=False, missing=[missing])
                    with patch("custom.climb_tower_neural.agent_callbacks.Interactor.capture",
                               return_value=result_frame), \
                            patch("custom.climb_tower_neural.note_page_reader.read_inventory", return_value=observation), \
                            patch("custom.climb_tower_neural.note_page_reader.read_until", return_value=None):
                        self.assertTrue(NoteContinue(runtime).run(
                            context, SimpleNamespace(node_name=result_node, box=result_box)))
                        self.assertTrue(NoteFinishResult(runtime).run(context, SimpleNamespace()))
                    if manual_stop:
                        context.tasker.post_stop()
                    return SimpleNamespace(status=SimpleNamespace(succeeded=not manual_stop))

                def read_shelf(**kwargs):
                    handler.interactor.update_image.assert_called_once()
                    context.run_action.assert_not_called()
                    self.assertEqual(runtime.notes.purchase_balance(melody), None if unread_until_later else result_count)
                    amount = coins - debit if debit is not None else None
                    data.current_coin = amount if amount is not None else -1
                    collector.record_wallet(session.observe_wallet(dict(coin=amount, coin_complete=amount is not None)))
                    return amount is not None

                handler.read_goods_page_info = read_shelf
                context.run_task = Mock(side_effect=run_task)
                chosen_item = session.shelf_snapshot().item(item.grid_num)
                self.assertEqual(chosen_item.price_roi, ITEM_ROIS[item.grid_num - 1]["price_roi"])
                self.assertEqual(snapshot(chosen_item), dict(snapshot(item), bought=False))
                flow = object.__new__(shop.ShopFlow)
                flow.context, flow.runtime, flow.handler, flow.data = context, runtime, handler, data
                flow.decision = shop.ShopDecision(action, 0, 0, chosen_item)
                flow.unread_note_slots = set()

                def buy_and_check_return(*_args):
                    success = flow.buy()
                    if partial_hud:
                        self.assertTrue(success)
                        self.assertEqual(runtime.notes.ledger.pending_source, "buy")
                        self.assertFalse(note_intervals)
                    if unread_until_later:
                        self.assertTrue(success)
                        self.assertIsNone(runtime.notes.purchase_balance(melody))
                        with patch("custom.climb_tower_neural.note_decision.read_full_inventory",
                                   return_value=BagInventoryRead(note_observation(result_count), True)):
                            self.assertEqual(runtime.note_decisions.read_bag_inventory(context, (melody,))["counts"][melody],
                                             result_count)
                    return success

                bag_observation = note_observation(result_count) if case == "unchanged_wallet" else None
                with patch.object(agent_callbacks, "run_model_shop", side_effect=buy_and_check_return), \
                        patch("custom.climb_tower_neural.note_decision.read_full_inventory",
                              return_value=BagInventoryRead(bag_observation, True)):
                    self.assertIs(agent_callbacks.Shop(runtime).run(context, SimpleNamespace(node_name="shop")),
                                  succeeds)
                context.run_task.assert_called_once()
                self.assertEqual(runtime.notes.ledger.inventory.snapshot["counts"][melody], result_count)
                self.assertEqual(data.current_coin, coins if manual_stop else coins - debit if debit is not None else -1)
                self.assertIs(context.tasker.stopping, not succeeds)
                first, bought = session.shelf_snapshot().items
                self.assertFalse(first.bought)
                self.assertEqual(bought.bought, succeeds)
                session.observe_shelf([Item(grid_num=1), item], shop_visit_id="shop")
                self.assertEqual(session.shelf_snapshot().items[1].bought, succeeds)
                self.assertFalse(any(interval.source_type == "battle" for interval in note_intervals))
                if succeeds and not partial_hud:
                    interval, = note_intervals
                    self.assertEqual((interval.source_type, interval.floor), ("buy", floor))
                    self.assertEqual(interval.after_counts[melody] - interval.before_counts[melody], item.quantity)
                else:
                    self.assertFalse(note_intervals)
                if collector.run is not None:
                    runtime.notes.finish("test_boundary", final=True)
                    collector.finish_run("test_boundary", completion_observed=False)
                records = research_database.export_payload(collector.research_store.database_path,
                                                           session.run_id)["tables"]["records"]
                purchase, = [json.loads(row["payload_json"]) for row in records if row["event_type"] == "purchase_result"]
                attempt, = [json.loads(row["payload_json"]) for row in records if row["event_type"] == "purchase_attempt"]
                for payload in (attempt, purchase):
                    self.assertEqual(payload["item"], snapshot(chosen_item))
                    self.assertFalse({"checked", "buy_type", "buy_priority"} & payload["item"].keys())
                delta_row, = [row for row in records if row["event_type"] == "note_delta"]
                delta = json.loads(delta_row["payload_json"])
                self.assertIs(purchase["operation_confirmed"], succeeds)
                self.assertIs(purchase["reward_committed"], succeeds and not unread_until_later)
                self.assertEqual(purchase["operation_id"], delta["operation_id"])
                self.assertEqual(delta["after"][melody], result_count)
                self.assertIs(delta["complete"], succeeds and not partial_hud)
                self.assertIs(delta["probability_eligible"], succeeds and not partial_hud)
                self.assertEqual(delta_row["quality_status"], "valid" if succeeds and not partial_hud else "partial")
                if not succeeds:
                    self.assertIn("purchase_debit_unconfirmed", delta["issues"])


if __name__ == "__main__":
    unittest.main()
