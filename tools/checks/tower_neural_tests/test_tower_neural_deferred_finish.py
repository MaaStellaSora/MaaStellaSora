"""Nested reward failures must retain the enclosing transaction outcome."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tower_temp_directory import TowerTempDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural.sampling_data import SamplingCollector
from tower_model_fixtures import initial_843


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
        from custom.climb_tower_neural import agent_callbacks, shop, research_database
        from custom.climb_tower_neural.interactor import FRAME_RECOGNITION, PIPELINE_ACTION, FrameObservation, PipelineAction
        from custom.climb_tower_neural.maa_hook import ValueModelRuntime
        from custom.climb_tower_neural.shop_ui.context import Item, ShopParams
        from custom.climb_tower_neural.tower_sampling_collector import ObservedShopHandler

        root = Path(__file__).resolve().parents[3]
        graph = json.loads((root / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_shop.json")
                           .read_text(encoding="utf-8"))

        for kind, cost, nested in (("BUY", 100, "take"), ("ENHANCE", 60, "take"),
                                  ("ENHANCE", 60, "confirmed")):
            with self.subTest(kind=kind, cost=cost, nested=nested), TowerTempDirectory() as directory:
                collector = SamplingCollector(directory, Mock())
                collector.start_intent("start", collector.session.prepare_run())
                collector.confirm_start("entered")
                run_id = collector.run["run_id"]
                collector.context = lambda context: context
                item = Item(grid_num=1, internal_name="potential_drink", quantity=1, price=100)
                before_coin = 410
                params = SimpleNamespace(potential_source="enhance", item_rois=ShopParams.item_rois[:1],
                                         item_translations=ShopParams.item_translations)
                data = SimpleNamespace(current_coin=before_coin, current_enhancement_cost=60 if kind == "BUY" else cost,
                    shop_type="normal", refresh_remaining=0, refresh_cost=100, params=params)
                tracker = Mock(state=replace(initial_843(), H=((1, 1, 1, 1),)))
                tracker.stage_shop_enhancement.side_effect = lambda *_: (tracker.state, tracker.state)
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

                def recognizes(node, overrides):
                    recognition = overrides.get(node, {}).get("recognition", graph[node].get("recognition", {}))
                    params = recognition.get("param", {})
                    if recognition.get("type") == "Or":
                        return any(recognizes(child, overrides) for child in params["any_of"])
                    if recognition.get("type") == "Custom":
                        self.assertEqual(params["custom_recognition"], FRAME_RECOGNITION)
                        argv = SimpleNamespace(node_name=node, image=None,
                            custom_recognition_param=str(params["custom_recognition_param"]))
                        return FrameObservation().analyze(context, argv) is not None
                    return True  # The shop page is present in this transaction test.

                def task(entry, *args, **kwargs):
                    if entry == shop.SHOP_FLOW_NODE:
                        overrides = args[0]
                        node = entry
                        for _ in graph:
                            description = graph[node]
                            action = overrides.get(node, {}).get("action", description.get("action", {}))
                            if action.get("type") == "Custom":
                                params = action["param"]
                                self.assertEqual(params["custom_action"], PIPELINE_ACTION)
                                argv = SimpleNamespace(node_name=node, custom_action_param=str(params["custom_action_param"]))
                                if not PipelineAction().run(context, argv):
                                    break
                            if context.tasker.stopping:
                                break
                            node = next(child for child in description["next"]
                                        if child in graph and recognizes(child, overrides))
                        else:
                            self.fail("The transaction graph did not stop on the injected failure")
                        return SimpleNamespace(status=SimpleNamespace(succeeded=False))
                    runtime.observe_wallet(dict(coin=before_coin-cost, coin_complete=True))
                    links = collector.session.current_action_links
                    source = "enhance" if kind == "ENHANCE" else "drink"
                    with collector.reads.capture("potential_callback", operation_id=links["operation_id"]):
                        page = collector.prepare_offer(SimpleNamespace(params=SimpleNamespace(potential_source=source),
                            core_potential=False, level_upped=False, reward_source=source))
                    candidate_page = offer(source=source, **page, origin_operation_id=links["operation_id"])
                    candidates = [dict(candidate, rarity=candidate["canonical_rarity"])
                                  for candidate in candidate_page["candidates"]]
                    offer_data = SimpleNamespace(params=SimpleNamespace(potential_source=source),
                        current_coin=before_coin-cost, refresh_cost=None, refresh_count=0,
                        core_potential=False, level_upped=False)
                    collector.rewards.observe_offer(candidates, offer_data, inventory=collector.inventory)
                    collector.emit("offer_observed", **candidate_page)
                    potential = SimpleNamespace(name="test", index=0)
                    collector.cache_selection(potential, page["offer_id"], "take")
                    runtime.pending_take = SimpleNamespace(potential=potential,
                        tracker=tracker, committed=False, evidence={}, data=offer_data, offer_id=page["offer_id"])

                    def finish_take(screen, pending, **kwargs):
                        if nested == "confirmed":
                            pending.evidence["take_confirmation"] = "potential_cards_changed"
                            return True
                        return False

                    with patch.object(agent_callbacks, "finish_potential_take", side_effect=finish_take) as take:
                        self.assertIsNotNone(runtime.pending_take.data)
                        self.assertIs(agent_callbacks.PotentialTake(runtime).run(context, SimpleNamespace()),
                                      nested == "confirmed")
                        screen = take.call_args.args[0]
                        self.assertIs(screen.context.tasker, context.tasker)
                    if nested == "confirmed":
                        tracker.selected.assert_called_once()
                        self.assertIsNone(runtime.pending_take)
                        runtime.stop_model(context, "test_after_take", phase="potential")
                    return SimpleNamespace(status=SimpleNamespace(succeeded=nested != "take"))

                context.run_task.side_effect = task
                def read_shelf(handler, **kwargs):
                    handler._scan_items = [item]
                    handler._publish_shelf()

                # Keep production purchase/ enhancement orchestration and failure callback;
                # only replace unrelated shelf OCR/navigation and the take recognizer.
                with patch.object(runtime.note_decisions, "prepare_decision_inventory", return_value=(True, False)), \
                     patch.object(agent_callbacks.Shop, "_init_data", return_value=data), \
                     patch.object(ObservedShopHandler, "read_main_page_info"), \
                     patch.object(ObservedShopHandler, "read_goods_page_info", autospec=True,
                                  side_effect=read_shelf):
                    self.assertFalse(agent_callbacks.Shop(runtime).run(context, SimpleNamespace(node_name="shop")))
                self.assertTrue(context.tasker.stopping)
                self.assertIsNone(collector.run)
                payload = research_database.export_payload(collector.research_store.database_path, run_id)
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
                    connection.executescript((Path(__file__).with_name("fixtures") / "research_views.sql").read_text(encoding="utf-8"))
                    self.assertEqual(connection.execute("SELECT usable_for_draw_statistics FROM potential_draw_validity").fetchall(),
                                     [(1,)])
                    self.assertEqual(connection.execute("SELECT count(*) FROM quality_issues WHERE code='unconfirmed_action_tail'").fetchone()[0], 0)
                    self.assertEqual(connection.execute("SELECT count(*) FROM quality_issues WHERE code='action_not_confirmed'").fetchone()[0], int(kind == "ENHANCE" and nested != "confirmed"))
                    if kind == "ENHANCE" and nested != "confirmed":
                        self.assertNotEqual(connection.execute("SELECT effective_quality_status FROM record_quality WHERE event_type='enhancement_result'").fetchone()[0], "valid")


if __name__ == "__main__":
    unittest.main()
