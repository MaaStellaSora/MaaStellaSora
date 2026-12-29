"""Shop decision state and routing through the neural Pipeline."""
import json
import jsonc
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.agent_callbacks import ShopTerminalDeparture
from custom.climb_tower_neural.critic.environment import sim
from tower_model_fixtures import live_model, page, tracker_at_quiz, tracker_from
from custom.climb_tower_neural.joint.shelf import prepare_shop
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop import ShopDecision, ShopFlow
from custom.climb_tower_neural.shop_ui.context import Item


class TowerNeuralShopStateTests(unittest.TestCase):
    def test_final_shop_matches_simulator_and_zero_weight_policy(self):
        # The simulator's last shop of the seeded 8+4+3 route, frozen with its shelf.
        previous = sim.PublicState(node=45, floor=20, cap=90, P=True, h=7, coins=1030, freeEnhance=False,
            shopOrdinal=3, k=4, seen=(103, 105, 108, 109, 117, 127),
            eBel=((5, 0, sim.ONE),), cBel=((5, 0, sim.ONE),),
            H=((1, 1, 6, 6, 1), (1, 2, 6, 5, 1), (1, 2, 6, 6, 4), (2, 2, 0, 1, 1), (2, 2, 0, 3, 1),
               (2, 2, 6, 6, 2), (3, 1, 0, 1, 1), (3, 1, 0, 3, 1), (3, 1, 6, 6, 1), (3, 2, 0, 1, 1)),
            pools=((6, 0), (0, 0, 6, 0), (0, 6, 6), (0, 0, 0, 0, 0), (), (0, 0, 0, 0, 0, 6, 0, 6)))
        unseen = replace(previous, phase="SHOP_UNSEEN", node=46, shopOrdinal=4)
        expected = replace(unseen, phase="SHOP", stock=((2, 1, 1), (0, 1, 0)))
        tracker = tracker_from(previous)
        tracker.observe_route("SHOP_UNSEEN", unseen.coins)
        self.assertEqual(tracker.state, unseen)
        items = []
        for drink_type, row in enumerate(expected.stock, 1):
            for price, count in zip(sim.DRINK_PRICES, row):
                for _ in range(count):
                    slot = len(items) + 1
                    items.append(Item(grid_num=slot,
                        internal_name="potential_drink", quantity=1, price=price,
                        trekker_specified=drink_type == 2))
        session = RunSession()
        session.observe_shelf(items, shop_visit_id="last")
        menu = prepare_shop(tracker.state, session.shelf_snapshot(), {},
            coins=expected.coins, restocks=expected.restocks, refresh_cost=100,
            enhancement_cost=0 if expected.freeEnhance else sim.PRICES[expected.paidIndex])
        self.assertEqual(menu.state, expected)
        self.assertEqual(tuple(action for action in menu.actions if action.kind != "BUY"),
                         tuple(action for action in sim.legal_actions(expected) if action.kind != "BUY"))
        buys = [action for action in menu.actions if action.kind == "BUY"]
        self.assertEqual(len(buys), len(items))
        self.assertEqual(len({action.key for action in buys}), len(items))
        self.assertEqual([menu.purchase_item(action).grid_num for action in buys],
                         [item.grid_num for item in items])

        decision = live_model().decide(menu.state, menu.actions, shop_menu=menu)
        self.assertEqual(decision.selected, max(decision.values, key=lambda row: row.ordinary_return))
        self.assertTrue(all(row.predicted_value == row.ordinary_return for row in decision.values))

    def test_shop_pipeline_routes_actions_and_terminal_departure(self):
        runtime = SimpleNamespace(session=RunSession())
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

    def test_enhancement_restores_only_the_unconsumed_checkout_state(self):
        cases = (
            (False, None, False, False, False),
            (False, 410, True, False, False),
            (False, 350, True, False, True),
            (False, 410, False, False, True),
            (True, 350, False, False, True),
            (False, None, False, True, False),
            (False, 350, False, True, True),
        )
        for returned, balance, rejected, throws, spent in cases:
            with self.subTest(returned=returned, balance=balance, rejected=rejected, throws=throws):
                tracker, session = tracker_at_quiz(), RunSession()
                tracker.preset_data["initial_inventory"] = [dict(tracker.catalogue[100], level=1)]
                tracker.initialize_bag_inventory()
                before = replace(tracker.state, phase="SHOP", coins=410, freeEnhance=False, paidIndex=0,
                                 eBel=((5, 0, Fraction(1)),))
                tracker._route = replace(tracker.route, state=before)
                decision = ShopDecision(sim.Action("ENHANCE", price=60))
                stop = Mock(return_value=False)

                def run_enhancement(checkout):
                    state = tracker.state
                    self.assertEqual((state.paidIndex, state.source.returnPhase), (1, "SHOP"))
                    if balance is not None:
                        reward = page(tracker, balance, "rare", source="enhance")
                        reward.potentials[0].old_level = 1
                        reward.potentials[0].new_level = 3 if rejected else 2
                        self.assertIs(checkout, session.pending_enhancement)
                        if rejected:
                            with self.assertRaises(sim.InvalidState):
                                checkout.observe_reward(tracker, reward)
                        else:
                            checkout.observe_reward(tracker, reward)
                    if throws:
                        raise RuntimeError("nested shop error")
                    return returned

                flow = SimpleNamespace(tracker=tracker, decision=decision,
                    runtime=SimpleNamespace(session=session),
                    handler=SimpleNamespace(enhance=run_enhancement), stop_after_failed_action=stop)
                if throws:
                    with self.assertRaisesRegex(RuntimeError, "nested shop error"):
                        ShopFlow.enhance(flow)
                else:
                    self.assertEqual(ShopFlow.enhance(flow), returned)
                if returned or throws:
                    stop.assert_not_called()
                else:
                    stop.assert_called_once_with("ENHANCE")
                self.assertIsNone(session.pending_enhancement)
                self.assertEqual(tracker.state.paidIndex, int(spent))
                self.assertEqual(tracker.state.coins, balance if balance is not None else 410)
                if not spent:
                    self.assertEqual(tracker.state, before)

if __name__ == "__main__":
    unittest.main()
