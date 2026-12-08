"""Nested reward failures must retain the enclosing transaction outcome."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tower_temp_directory import TowerTempDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural.sampling_data import SamplingCollector


def offer(**overrides):
    value = dict(offer_id="offer-1", reward_chain_id="reward-1", source="battle",
        source_type="battle", floor=1, floor_complete=True, same_page_read_index=1,
        candidate_read_complete=True, candidates_complete=True, recognition_consistent=True,
        candidates=[dict(slot=0, role=1, potential_id=101, character_id=1,
            canonical_rarity="rare", level_before=0, offered_level_after=1,
            level_delta=1, target_level=3, recognition_status="ok")], owned=[], owned_complete=True)
    value.update(overrides)
    return value


class DeferredFinishTests(unittest.TestCase):
    def test_real_shop_and_take_failure_export_results_and_usable_offer(self):
        from contextlib import nullcontext, closing
        from dataclasses import replace
        from types import MethodType
        import json
        import sqlite3
        from custom.climb_tower_neural import agent_callbacks, shop, research_data
        from custom.climb_tower_neural.maa_hook import ValueModelRuntime
        from custom.climb_tower_neural.tower_sampling_collector import ObservedShopHandler

        for kind, cost, nested in (("BUY", 100, "take"), ("ENHANCE", 60, "take"),
                                  ("ENHANCE", 60, "confirmed")):
            with self.subTest(kind=kind, cost=cost, nested=nested), TowerTempDirectory() as directory:
                collector = SamplingCollector(directory, Mock())
                collector.start_intent("start")
                collector.confirm_start("entered")
                run_id = collector.run["run_id"]
                collector.context = lambda context: context
                item = SimpleNamespace(grid_num=1, internal_name="potential_drink", quantity=1,
                    price=100, bought=False, trekker_specified=False, price_roi=[0, 0, 1, 1])
                before_coin = 410
                data = SimpleNamespace(current_coin=before_coin, current_enhancement_cost=60 if kind == "BUY" else cost,
                    shop_type="normal", refresh_remaining=0, refresh_cost=100, goods_missing=[],
                    items=[item], params=SimpleNamespace(potential_source="enhance"))
                tracker = Mock(state=replace(shop.sim.initial_843(), H=((1, 1, 1, 1),)))
                chosen = shop.Action(kind, index=1, price=cost, key="chosen")
                tracker.choose.return_value = chosen
                tracker.identity_pools.available = True
                runtime = SimpleNamespace(collector=collector, session=collector.session, tracker=tracker,
                    notes=Mock(), note_decisions=Mock(), logger=Mock(),
                    policy_mode="model", requested=Mock(return_value=True), confirm_start=Mock(),
                    ensure_tracker=Mock(return_value=True), require_tracker=Mock(return_value=tracker),
                    model_ready=Mock(return_value=True), decision_context=Mock(return_value={}),
                    ui_logs=SimpleNamespace(scope=lambda *args: nullcontext()))
                runtime.stop_model = MethodType(ValueModelRuntime.stop_model, runtime)
                runtime.observe_wallet = lambda reading: collector.record_wallet(collector.session.observe_wallet(reading))
                runtime.prepare_shop_menu = lambda state, candidates, shelf, **quotes: SimpleNamespace(
                    state=state, actions=candidates, shelf=shelf, purchase_item=lambda action: shelf.item(1))
                context = Mock()
                context.tasker.stopping = False
                context.tasker.post_stop.side_effect = lambda: setattr(context.tasker, "stopping", True)
                context.get_node_data.return_value = {}
                runtime.observe_wallet(dict(coin=before_coin, coin_complete=True))

                def task(*args, **kwargs):
                    runtime.observe_wallet(dict(coin=before_coin-cost, coin_complete=True))
                    links = collector.session.current_action_links
                    source = "enhance" if kind == "ENHANCE" else "drink"
                    with collector.capture("potential_callback", operation_id=links["operation_id"]):
                        chain = collector.reward_chain(source)
                    collector.emit("offer_observed", **offer(source=source,
                        reward_chain_id=chain["reward_chain_id"], origin_operation_id=chain["origin_operation_id"]))
                    collector.pending_selection = dict(offer_id="offer-1", operation_id="take",
                        reward_chain_id=chain["reward_chain_id"], source_type=source, source_raw=source,
                        selected=offer()["candidates"][0])
                    runtime.pending_take = SimpleNamespace(potential=SimpleNamespace(name="test"),
                        tracker=tracker, committed=False, evidence={})
                    with patch.object(agent_callbacks, "finish_potential_take", return_value=nested == "confirmed"):
                    def finish_take(screen, pending, **kwargs):
                        if nested == "confirmed":
                            pending.evidence["take_confirmation"] = "potential_cards_changed"
                            return True
                        return False
                        self.assertIs(agent_callbacks.PotentialTake(runtime).run(context, SimpleNamespace()),
                                      nested == "confirmed")
                    if nested == "confirmed":
                        tracker.selected.assert_called_once()
                        self.assertIsNone(runtime.pending_take)
                        runtime.stop_model(context, "test_after_take", phase="potential")
                    return SimpleNamespace(status=SimpleNamespace(succeeded=nested != "take"))

                context.run_task.side_effect = task
                # Keep production purchase/ enhancement orchestration and failure callback;
                # only replace unrelated shelf OCR/navigation and the take recognizer.
                with patch.object(agent_callbacks.Shop, "_init_data", return_value=data), \
                with patch.object(runtime.note_decisions, "prepare_decision_inventory", return_value=(True, False)), \
                     patch.object(ObservedShopHandler, "read_main_page_info"), \
                     patch.object(ObservedShopHandler, "read_goods_page_info"), \
                     patch.object(shop.ModelShopInteractor, "back_to_main_page", return_value=True), \
                     patch.object(agent_callbacks, "PotentialInteractor", return_value=Mock()):
                    self.assertFalse(agent_callbacks.Shop(runtime).run(context, SimpleNamespace(node_name="shop")))
                self.assertTrue(context.tasker.stopping)
                self.assertIsNone(collector.run)
                payload = research_data.export_payload(collector.research_store.database_path, run_id)
                rows = payload["tables"]["records"]
                event = "purchase_result" if kind == "BUY" else "enhancement_result"
                outcome = next(row for row in rows if row["event_type"] == event)
                fields = json.loads(outcome["payload_json"])
                if nested == "confirmed":
                    gained = next(row for row in rows if row["event_type"] == "selection_ui_transition_observed")
                    self.assertTrue(json.loads(gained["payload_json"])["operation_confirmed"])
                    self.assertEqual(fields["confirmation_record_id"], gained["record_id"])
                self.assertIs(fields["pipeline_succeeded"], nested != "take")
                self.assertTrue(fields["debit_confirmed"])
                if kind == "ENHANCE":
                    self.assertIs(fields["operation_confirmed"], nested == "confirmed")
                    self.assertEqual(fields["confirmation_status"], "confirmed" if nested == "confirmed" else "unconfirmed")
                    self.assertEqual((fields["coin_before"], fields["coin_after"]), (before_coin, before_coin-cost))
                else:
                    self.assertFalse(fields["reward_committed"])
                self.assertLess(outcome["sequence"], next(row["sequence"] for row in rows
                                                       if row["event_type"] == "exploration_end"))
                with closing(sqlite3.connect(collector.research_store.database_path)) as connection:
                    self.assertEqual(connection.execute("SELECT usable_for_draw_statistics FROM potential_draw_validity").fetchall(),
                                     [(1,)])
                    self.assertEqual(connection.execute("SELECT count(*) FROM quality_issues WHERE code='unconfirmed_action_tail'").fetchone()[0], 0)
                    self.assertEqual(connection.execute("SELECT count(*) FROM quality_issues WHERE code='action_not_confirmed'").fetchone()[0], int(kind == "ENHANCE" and nested != "confirmed"))
                    if kind == "ENHANCE" and nested != "confirmed":
                        self.assertNotEqual(connection.execute("SELECT effective_quality_status FROM record_quality WHERE event_type='enhancement_result'").fetchone()[0], "valid")


if __name__ == "__main__":
    unittest.main()
