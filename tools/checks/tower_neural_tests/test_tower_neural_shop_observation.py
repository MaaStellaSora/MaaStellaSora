"""Keep real shelf state and refresh outcomes independent of their records."""
from dataclasses import replace
import json
import jsonc
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tower_temp_directory import TowerTempDirectory


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from tower_model_fixtures import live_model, initial_843, tracker_from
from custom.climb_tower_neural import ui_flow
from custom.climb_tower_neural.agent_callbacks import ShopTerminalDeparture
from custom.climb_tower_neural.critic.environment import sim
from custom.climb_tower_neural.maa_hook import ValueModelRuntime
from custom.climb_tower_neural.pages import BY_NAME
from custom.climb_tower_neural.sampling_data import SamplingCollector
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop import EnhancementCheckout, ShopFlow
from custom.climb_tower_neural.shop_ui.context import ShopContext
from custom.climb_tower_neural.tower_sampling_collector import ObservedShopHandler


class TowerNeuralShopObservationTests(unittest.TestCase):
    def test_shop_recovery_waits_for_an_uncovered_menu_or_shelf(self):
        flow = SimpleNamespace(page_restored=False)
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for page in ("shop", "shop_main"):
            for foreground in (None, "bag", "note_confirm", "purchase_confirm", "potential"):
                hits = {BY_NAME[page].node}
                if foreground:
                    hits.add(BY_NAME[foreground].node)
                context.run_recognition = lambda node, _: SimpleNamespace(hit=node in hits)
                self.assertEqual(bool(ShopFlow.decision_ready(flow, context, None)), foreground is None)

    def test_missing_fee_uses_shop_history_and_later_ocr_corrects_the_tier(self):
        handler, collector, _ = self.make_handler()
        ui = handler.interactor
        ui.coins["before"] = 2000
        ui.is_main_page = Mock(return_value=True)
        ui.check_shop_type = Mock(return_value="regular")
        ui.get_enhancement_cost = Mock(side_effect=[-1, -1, 260, -1, -1])
        ui.update_image = Mock()
        debits = iter((0, 60, 260))

        def enhance(checkout, quote):
            collector.rewards.last_enhancement_take = collector.session.current_action_links["operation_id"], "take"
            ui.coins["before"] -= next(debits)
            return SimpleNamespace(status=SimpleNamespace(succeeded=True))

        ui.enhance = enhance
        runtime = Mock(collector=collector, session=collector.session)
        runtime.notes.purchase_inventory.return_value = {}
        tracker = tracker_from(replace(initial_843(), H=((1, 1, 6, 1, 1),)))
        runtime.require_tracker.return_value = tracker
        tracker.holdings = SimpleNamespace(pools=SimpleNamespace(available=True))
        tracker.observe_route = Mock()
        prices = []

        def choose(*, shop_menu, labels):
            enhance = next(action for action in shop_menu.actions if action.kind == "ENHANCE")
            prices.append(enhance.price)
            return SimpleNamespace(action=enhance if len(prices) <= 3 else sim.Action("LEAVE"), purchases=())

        tracker.choose = choose
        with patch.object(runtime.note_decisions, "prepare_decision_inventory", return_value=(True, False)), \
             patch.object(ShopContext, "from_node", return_value=handler.data), \
             patch("custom.climb_tower_neural.shop.ShopInteractor", return_value=ui):
            for _ in range(2):
                flow = ShopFlow(ui.context, "shop", runtime, lambda *_: handler)
                self.assertTrue(flow.read_main())
                self.assertTrue(flow.initialize_shelf())
                for stage in range(5):
                    self.assertTrue(flow.prepare_decision())
                    self.assertTrue(flow.choose())
                    if flow.decision.action.kind == "LEAVE":
                        flow.confirm_leave()
                        break
                    self.assertTrue(flow.enhance())
                self.assertTrue(flow.departed)
        self.assertEqual(prices, [0, 60, 260, 340, 60])
        results = [call.kwargs for call in collector.emit.call_args_list if call.args == ("enhancement_result",)]
        self.assertEqual([(r.get("estimated_enhancement_cost"), r["purchase_debit"], r["debit_confirmed"])
                          for r in results], [(0, 0, None), (60, 60, None), (None, 260, True)])
        # Parent routing reads the published outcome after the shop subtask ends.
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        for terminal in (False, True):
            runtime.session.shop_terminal_departure = terminal
            self.assertEqual(ShopTerminalDeparture(runtime).analyze(context, None) is not None, terminal)
        pipeline = ROOT / "assets/resource/base/pipeline/climb_tower"
        nodes = json.loads((pipeline / "climb_tower_neural_shop.json").read_text(encoding="utf-8"))
        native = jsonc.loads((pipeline / "climb_tower_agent.json").read_text(encoding="utf-8"))
        self.assertEqual(nodes["星塔_神经网络_商店_离塔后续"]["next"],
                         native["星塔_节点_商店_离开星塔_agent"]["next"])
        self.assertEqual(nodes["星塔_神经网络_商店_末店离塔已确认"]["recognition"]["param"]["any_of"],
                         [node.removeprefix("[JumpBack]") for node in native["星塔_节点_商店_离开星塔_agent"]["next"]])
        self.assertEqual(nodes["星塔_神经网络_商店_刷新首点"]["next"], ["星塔_神经网络_商店_刷新结果"])
        self.assertFalse(any("刷新补点" in node for node in nodes))
        prefix = "星塔_神经网络_商店_"
        self.assertEqual(nodes[prefix + "决策"]["next"], [prefix + "货架操作", prefix + "主页操作"])
        for page, operations, ready in (
            ("货架", ["选择购买", "选择刷新"], "星塔_节点_商店_确认处于购物界面_agent"),
            ("主页", ["选择强化", "选择离店"], "星塔_节点_商店_回到商店层_agent"),
        ):
            operation_nodes = [prefix + name for name in operations]
            self.assertEqual(nodes[prefix + page + "操作"]["next"][0], prefix + page + "已就绪")
            self.assertEqual(nodes[prefix + page + "操作"]["recognition"],
                {"type": "Or", "param": {"any_of": operation_nodes}})
            self.assertEqual(nodes[prefix + page + "已就绪"]["recognition"]["param"]["all_of"], [ready])
            self.assertEqual(nodes[prefix + page + "已就绪"]["next"], operation_nodes)
        return_home = "星塔_节点_商店_万能返回商店层_agent"
        task_path = ROOT / "assets/interface/tasks/climb_tower_neural.json"
        overrides = json.loads(task_path.read_text(encoding="utf-8"))["task"][0]["pipeline_override"]
        self.assertEqual(nodes[prefix + "主页操作"]["next"], [prefix + "主页已就绪", "[JumpBack]" + return_home])
        self.assertEqual(overrides[return_home], {"rate_limit": 200, "on_error": [prefix + "页面切换失败"]})
        self.assertNotIn("星塔_节点_商店_点击强化_agent", overrides)
        entrance = "星塔_节点_商店_强化_进入潜能选择_agent"
        for stage in ("强化首点", "强化补点等待"):
            self.assertEqual(nodes[prefix + stage]["next"][:2], [entrance, prefix + "强化等待拿走"])
        for stage in ("强化等待拿走", "强化补点"):
            self.assertEqual(nodes[prefix + stage]["next"], [entrance])
        self.assertEqual(nodes[prefix + "货架操作"]["on_error"], [prefix + "页面切换失败"])

    def test_enhancement_can_only_reuse_the_confirmed_exact_debit_on_the_shop_menu(self):
        handler, _, _ = self.make_handler()
        ui = handler.interactor
        ui.enhance = Mock(return_value=SimpleNamespace(status=SimpleNamespace(succeeded=True), node_id_list=[]))
        ui.update_image = Mock()
        ui.is_main_page = Mock(return_value=True)

        def unread_menu():
            handler.session.observe_wallet(dict(coin=None, coin_complete=False))
            return -1

        ui.failure_evidence = Mock(return_value=dict(last_page="shop_main", visible_coin=None))
        ui.get_current_coin = unread_menu
        ui.get_enhancement_cost = Mock(return_value=340)
        handler.data.shop_type = "regular"
        with patch.object(ui_flow, "observe_frame", return_value=None):
            for price, taken, balance, accepted in ((340, True, 10, True), (-1, True, 10, False),
                    (340, False, 10, False), (340, True, 11, False)):
                handler.data.current_coin, handler.data.current_enhancement_cost = 350, price
                wallet = handler.session.observe_wallet(dict(coin=balance, coin_complete=True))
                checkout = EnhancementCheckout(None, None, model_wallet=balance,
                    reward_observed=True, reward_taken=taken)
                self.assertEqual(handler.enhance(checkout), accepted)
                if not accepted:
                    self.assertEqual(checkout.pipeline_failure["last_page"], "shop_main")
                self.assertEqual(handler.data.current_coin, 10 if accepted else -1)
                self.assertFalse(handler.session.current_wallet_observation["coin_complete"])
                with handler.session.purchase_wallet_capture("next") as capture:
                    self.assertEqual(capture["before_wallet"] == wallet, accepted)
                    self.assertIsNone(capture["pipeline_wallet"])

    def make_handler(self):
        directory = TowerTempDirectory()
        self.addCleanup(directory.cleanup)
        session = RunSession()
        session.begin_run()
        collector = SamplingCollector(Path(directory.name), Mock(), session=session)
        collector.begin_task("cn")
        collector.start_intent("start", collector.session.prepare_run())
        collector.confirm_start("entered")
        collector.emit = Mock(wraps=collector.emit)
        runtime = ValueModelRuntime.__new__(ValueModelRuntime)
        runtime.session, runtime.collector = session, collector
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False,
            controller=SimpleNamespace(cached_image="before")), run_task=Mock())
        interactor = SimpleNamespace(context=context, image="before",
            is_shopping=Mock(return_value=True),
            get_refresh_cost=Mock(return_value=80), get_refresh_remaining=Mock(return_value=1),
            is_specified_drink=Mock(return_value=False), coins={"before": 410, "after-1": 330, "after-2": 330})
        readings = []

        def get_coin():
            amount = interactor.coins[interactor.image]
            readings.append(runtime.observe_wallet(dict(coin=amount, coin_complete=True, recognition_status="ok")))
            return amount

        interactor.get_current_coin = Mock(side_effect=get_coin)
        params = SimpleNamespace(lang="cn", item_translations={"potential_drink": {"cn": ["drink"]}},
            item_rois=[dict(name_roi=[slot, 0, 1, 1], price_roi=[slot, 1, 1, 1],
                            item_roi=[slot, 0, 1, 2]) for slot in range(8)])
        data = ShopContext(params, current_coin=410, refresh_remaining=1,
            refresh_remaining_observed=1, refresh_remaining_basis="ocr", refresh_cost=80)
        handler = ObservedShopHandler(interactor, data, collector)
        handler._get_item_name_and_quantity = Mock(return_value=("potential_drink", 1))
        handler._get_item_price = Mock(return_value=100)
        return handler, collector, readings

    def test_refresh_keeps_first_paid_shelf_when_click_effect_hides_counter(self):
        handler, collector, readings = self.make_handler()
        ui = handler.interactor
        ui.coins.update(before=1056, obscured=956)
        ui.get_refresh_cost.return_value = 100
        handler.data.refresh_remaining = handler.data.refresh_remaining_observed = 2
        handler.data.refresh_cost = 100
        self.assertTrue(handler.read_goods_page_info())
        original = handler.stock_generation_id
        ui.get_refresh_remaining.return_value = -1

        def refresh_pipeline(context, entry, observers):
            self.assertIsNotNone(observers["星塔_神经网络_商店_刷新结果"](context, "obscured"))

        with patch.object(ui_flow, "run_observed_task", side_effect=refresh_pipeline) as task:
            receipt = handler.refresh()
        task.assert_called_once()
        self.assertTrue(receipt.confirmed)
        self.assertEqual((receipt.debit_coin, handler.data.refresh_remaining), (956, 1))
        self.assertEqual(handler.data.refresh_remaining_basis, "confirmed_refresh_debit_and_new_stock")
        self.assertNotEqual(handler.stock_generation_id, original)
        record, = [call.kwargs for call in collector.emit.call_args_list if call.args[0] == "shop_refresh_result"]
        self.assertEqual(record["wallet_observation_id"], readings[-1]["observation_id"])

    def test_last_refresh_accepts_identical_goods_and_links_its_final_frame_wallet(self):
        handler, collector, readings = self.make_handler()
        self.assertTrue(handler.read_goods_page_info())
        before_shelf = handler.session.shelf_snapshot()
        before_generation = handler.stock_generation_id
        collector.emit.reset_mock()

        def refresh_pipeline(context, entry, observers):
            self.assertEqual(entry, "星塔_神经网络_商店_刷新首点")
            for frame in ("after-1", "after-2"):
                observers["星塔_神经网络_商店_刷新结果"](context, frame)
            return SimpleNamespace(status=SimpleNamespace(succeeded=True))

        with patch.object(ui_flow, "run_observed_task", side_effect=refresh_pipeline) as wait:
            receipt = handler.refresh()
        self.assertTrue(receipt.confirmed)
        self.assertEqual(receipt.debit_coin, 330)

        wait.assert_called_once()
        handler.interactor.get_refresh_remaining.assert_not_called()
        handler.interactor.context.run_task.assert_not_called()
        self.assertEqual(handler.session.shelf_snapshot().items, before_shelf.items)
        self.assertEqual((handler.data.refresh_remaining, handler.data.refresh_remaining_observed), (0, -1))
        self.assertNotEqual(handler.stock_generation_id, before_generation)
        actions = [call for call in collector.emit.call_args_list
                   if call.args[0] in {"shop_refresh_result_attempt", "shop_observed", "shop_refresh_result"}]
        self.assertEqual([call.args[0] for call in actions],
                         ["shop_refresh_result_attempt", "shop_observed", "shop_refresh_result"])
        attempt, stock, result = (call.kwargs for call in actions)
        self.assertTrue(result["success"])
        self.assertTrue(result["stock_read_complete"])
        self.assertFalse(result["shelf_changed"])
        self.assertTrue(result["debit_confirmed"])
        self.assertTrue(result["refresh_remaining_decreased"])
        self.assertEqual((result["coin_before"], result["coin_after"]), (410, 330))
        self.assertEqual(result["next_stock_scan_id"], stock["stock_scan_id"])
        self.assertEqual(result["wallet_observation_id"], readings[-1]["observation_id"])
        self.assertEqual(result["operation_id"], attempt["operation_id"])
        self.assertEqual({reading["operation_id"] for reading in readings[1:]}, {result["operation_id"]})
        self.assertIsNone(collector.session.current_action_links["operation_id"])

        handler.session.mark_shelf_purchased(before_shelf.item(1))
        refreshed = handler.session.shelf_snapshot()
        self.assertFalse(refreshed.item(1).bought)
        self.assertEqual(refreshed.type_counts, {"potential_drink": 16})
        handler.session.mark_shelf_purchased(refreshed.item(1))
        self.assertTrue(handler.read_goods_page_info(refresh_exhausted=True))
        supplemented = handler.session.shelf_snapshot()
        self.assertEqual(supplemented.generation_id, refreshed.generation_id)
        self.assertTrue(supplemented.item(1).bought)

    def test_partial_refresh_publishes_same_missing_slot_for_runtime_and_research(self):
        for stopping in (False, True):
            with self.subTest(stopping=stopping):
                handler, collector, _ = self.make_handler()
                self.assertTrue(handler.read_goods_page_info())
                previous = handler.session.shelf_snapshot()
                collector.emit.reset_mock()
                handler.data.params.item_translations["melody_of_aqua"] = {"cn": ["note"]}
                handler._get_item_name_and_quantity.side_effect = lambda roi: (
                    ("melody_of_aqua", 5) if roi["name_roi"][0] == 7 else ("potential_drink", 1))
                handler._get_item_price.side_effect = lambda roi, name, quantity: -1 if name == "melody_of_aqua" else 100

                def refresh_pipeline(context, entry, observers):
                    for frame in ("after-1", "after-2"):
                        self.assertIsNone(observers["星塔_神经网络_商店_刷新结果"](context, frame))
                    context.tasker.stopping = stopping
                    return SimpleNamespace(status=SimpleNamespace(succeeded=False))

                with patch.object(ui_flow, "run_observed_task", side_effect=refresh_pipeline):
                    result = handler.refresh()
                stock = [call.kwargs for call in collector.emit.call_args_list if call.args[0] == "shop_observed"]
                receipt, = [call.kwargs for call in collector.emit.call_args_list if call.args[0] == "shop_refresh_result"]
                self.assertEqual(result.confirmed, not stopping)
                if stopping:
                    self.assertEqual(handler.session.shelf_snapshot(), previous)
                    self.assertFalse(stock)
                    self.assertFalse(receipt["result"])
                    self.assertEqual(receipt["coin_after"], 330)
                    self.assertFalse(receipt["operation_confirmed"])
                    continue

                shelf = handler.session.shelf_snapshot()
                self.assertEqual(shelf.completeness.missing, ("shop_slot_8_price",))
                self.assertEqual(ShopFlow.missing_shelf_fields(SimpleNamespace(data=handler.data), shelf), [])
                self.assertEqual(stock[0]["missing"], list(shelf.completeness.missing))
                self.assertIsNone(stock[0]["slots"][-1]["effective_price"])
                self.assertEqual(receipt["next_stock_scan_id"], stock[0]["stock_scan_id"])
                self.assertTrue(receipt["operation_confirmed"])
                self.assertTrue(receipt["debit_confirmed"])
                self.assertFalse(receipt["stock_read_complete"])

                runtime = ValueModelRuntime.__new__(ValueModelRuntime)
                runtime.collector, runtime.session = collector, handler.session
                runtime.model = live_model()
                runtime.model.concerto_weight = 2
                runtime.notes = SimpleNamespace(unread_reason=None, purchase_inventory=lambda: {})
                tracker = tracker_from(initial_843())
                tracker.holdings = SimpleNamespace(pools=SimpleNamespace(available=True))
                tracker.choose = Mock(return_value=SimpleNamespace(action=sim.Action("LEAVE"), purchases=()))
                flow = object.__new__(ShopFlow)
                flow.runtime, flow.tracker, flow.handler, flow.data = runtime, tracker, handler, handler.data
                flow.unread_note_slots = set()
                flow.remaining_actions = ()
                self.assertTrue(flow.choose())
                menu = tracker.choose.call_args.kwargs["shop_menu"]
                self.assertEqual(menu.shelf, shelf)
                self.assertIs(menu.shelf.completeness.fields_complete, receipt["stock_read_complete"])
                self.assertNotIn(8, [menu.purchase_item(action).grid_num for action in menu.actions
                                     if action.kind in ("BUY", "BUY_NOTE")])
                decision = runtime.model.decide(menu.state, menu.actions, shop_menu=menu)
                self.assertIn("shop_note_fields_incomplete", decision.input_issues)
                self.assertEqual(decision.concerto_weight, 2)

    def test_refresh_keeps_separate_chosen_and_checkout_quotes(self):
        for wallet, accepts_shelf, debit_coin in ((330, False, 330), (340, True, None)):
            with self.subTest(wallet=wallet):
                handler, collector, _ = self.make_handler()
                self.assertTrue(handler.read_goods_page_info())
                before_generation = handler.stock_generation_id
                handler.interactor.coins.update({"before": 420, "after-1": wallet, "after-2": wallet})

                def refresh_pipeline(context, entry, observers):
                    for frame in ("after-1", "after-2"):
                        observers["星塔_神经网络_商店_刷新结果"](context, frame)
                    return SimpleNamespace(status=SimpleNamespace(succeeded=True))

                with patch.object(ui_flow, "run_observed_task", side_effect=refresh_pipeline):
                    result = handler.refresh()
                self.assertEqual((result.confirmed, result.debit_coin), (accepts_shelf, debit_coin))
                self.assertEqual(handler.stock_generation_id != before_generation, accepts_shelf)
                record = next(call.kwargs for call in collector.emit.call_args_list
                              if call.args[0] == "shop_refresh_result")
                self.assertFalse(record["result"])
                self.assertEqual(record["coin_after"], wallet)
                if accepts_shelf:
                    self.assertTrue(record["stock_read_complete"])
                    self.assertFalse(record["debit_confirmed"])

    def test_refresh_does_not_treat_the_pre_click_wallet_as_a_debit(self):
        handler, collector, _ = self.make_handler()
        self.assertTrue(handler.read_goods_page_info())
        generation = handler.stock_generation_id
        handler.interactor.coins["before"] = 330
        with patch.object(ui_flow, "run_observed_task",
                          return_value=SimpleNamespace(status=SimpleNamespace(succeeded=False))):
            result = handler.refresh()
        self.assertFalse(result.confirmed)
        self.assertIsNone(result.debit_coin)
        self.assertEqual(result.missing, ("current_coin",))
        self.assertEqual(handler.stock_generation_id, generation)
        record = next(call.kwargs for call in collector.emit.call_args_list
                      if call.args[0] == "shop_refresh_result")
        self.assertFalse(record["result"])
        self.assertIsNone(record["coin_after"])
        self.assertIsNone(record["debit_confirmed"])


if __name__ == "__main__":
    unittest.main()
