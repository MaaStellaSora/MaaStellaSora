"""Compare observed shops with the same seeded simulator route and shelf."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from random import Random
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.critic.environment import heuristic_action, legal_actions, sim
from custom.climb_tower_neural.decision_log import forecast_rows, log_forecast
from custom.climb_tower_neural.observation import ObservationTracker
from custom.climb_tower_neural.potential_adapter import prepare_actions
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.value_model import ValueModel


def replay_shop(seed, ordinal):
    rng = Random(seed)
    state = sim.initial_843()
    latent = sim.sample_latent(state, rng)
    while state.phase != "END":
        action = sim.FORCED_ACTIONS.get(state.phase) or heuristic_action(state)
        step = sim.step(state, action, rng, latent, collapse_forced=False)
        if step.state.phase == "SHOP_UNSEEN" and step.state.shopOrdinal == ordinal:
            shelf = sim.advance_to_decision(step.state, rng, step.latent).state
            return state, step.state, shelf
        state, latent = step.state, step.latent
    raise AssertionError(f"Did not reach shop {ordinal}")


def tracker_from(state):
    tracker = ObservationTracker.__new__(ObservationTracker)
    tracker.state, tracker.collector, tracker.logger = state, None, Mock()
    tracker.session = RunSession()
    tracker.coins_uncertain, tracker.route_estimated = False, False
    tracker.pending_event = None
    tracker.route_candidates = ((state.node, state.k, state.cBel, sim.ONE),)
    return tracker


class TowerNeuralShopStateTests(unittest.TestCase):
    def test_final_shop_matches_simulator_route_and_shelf(self):
        previous, unseen, expected = replay_shop(16, 4)
        tracker = tracker_from(previous)
        tracker.observe_route("SHOP_UNSEEN", unseen.coins)
        self.assertEqual(tracker.state, unseen)
        items, candidates = [], []
        for drink_type, row in enumerate(expected.stock, 1):
            for price, count in zip(sim.DRINK_PRICES, row):
                for _ in range(count):
                    slot = len(items) + 1
                    items.append(dict(slot=slot,
                        internal_name="potential_drink", quantity=1, price=price,
                        bought=False, trekker_specified=drink_type == 2))
                    candidates.append(sim.Action("BUY", index=slot, price=price))
        candidates.extend(action for action in legal_actions(expected) if action.kind != "BUY")
        menu = prepare_shop(tracker.state, candidates, tracker.session.shelf_snapshot(), {},
            enhancement_cost=0 if expected.freeEnhance else sim.PRICES[expected.paidIndex])
        self.assertEqual(menu.state, expected)
        self.assertEqual(tuple(action for action in menu.actions if action.kind != "BUY"),
                         tuple(action for action in legal_actions(expected) if action.kind != "BUY"))
        buys = [action for action in menu.actions if action.kind == "BUY"]
        self.assertEqual(len(buys), len(items))
        self.assertEqual(len({action.key for action in buys}), len(items))
        self.assertEqual([menu.purchase_item(action).grid_num for action in buys],
                         [item.grid_num for item in items])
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
                tracker = tracker_at_quiz()
                held = tracker.identify("card_1_0", role=1, rarity="rare")
                tracker.preset_data["initial_inventory"] = [dict(held, level=1)]
                tracker.initialize_bag_inventory()
                before = replace(tracker.state, phase="SHOP", coins=410, freeEnhance=False, paidIndex=0,
                                 eBel=((5, 0, Fraction(1)),))
                tracker._route = replace(tracker.route, state=before)
                decision = ShopDecision(sim.Action("ENHANCE", price=60), 60, 0)
                stop = Mock(return_value=False)

    def test_final_shop_actor_changes_choice_but_keeps_value_forecast(self):
        model = ValueModel()
        shelf = replay_shop(7, 4)[2]
        decision = model.decide(replace(shelf, coins=100))
        self.assertEqual(decision["action_record"]["kind"], "ENHANCE")
        # Reference FP32 forecasts for this shelf favour the 100-coin drink.
        best_forecast = max(decision["values"], key=lambda row: row["predicted_value"])
        self.assertEqual(best_forecast["action_record"]["kind"], "BUY")
        self.assertAlmostEqual(decision["q"], 0.779244, places=4)
        self.assertAlmostEqual(decision["policy_score"], 0.746583, places=4)
        self.assertEqual(decision["expected_total"], decision["objective_current_value"] + decision["q"])
        actions = legal_actions(replace(shelf, coins=100))
        rows = forecast_rows(decision, actions, decision["ordinary_score"], decision["objective_current_value"],
                             {action: action.kind for action in actions})
        logger = Mock()
        log_forecast(logger, decision["expected_total"], rows, decision["values"])
        message = logger.info.call_args.args[1]
        self.assertIn("→ +0.75 ENHANCE", message["options"])
        self.assertEqual(message["expected_total"], decision["expected_total"])
        for coins, active in ((280, True), (281, False)):
            rows = model.decide(replace(shelf, coins=coins))["values"]
            self.assertEqual(any(row["predicted_value"] != row["policy_score"] for row in rows), active)
            leave = next(row for row in rows if row["action_record"]["kind"] == "LEAVE")
            self.assertEqual((leave["predicted_value"], leave["policy_score"]), (0, 0))
                def run_enhancement():
                    state = tracker.state
                    self.assertEqual((state.paidIndex, state.source.returnPhase), (1, "SHOP"))
                    if balance is not None:
                        reward = page(balance, "rare")
                        reward.params.potential_source = "enhance"
                        reward.potentials[0].old_level = 1
                        reward.potentials[0].new_level = 3 if rejected else 2
                        checkout = tracker.session.pending_enhancement
                        if rejected:
                            with self.assertRaises(sim.InvalidState):
                                checkout.observe_reward(tracker, reward)
                        else:
                            checkout.observe_reward(tracker, reward)
                    if throws:
                        raise RuntimeError("nested shop error")
                    return returned

                flow = SimpleNamespace(tracker=tracker, decision=decision,
                    runtime=SimpleNamespace(session=tracker.session),
                    handler=SimpleNamespace(_enhance=run_enhancement), stop_after_failed_action=stop)
                if throws:
                    with self.assertRaisesRegex(RuntimeError, "nested shop error"):
                        ShopFlow.enhance(flow)
                else:
                    self.assertEqual(ShopFlow.enhance(flow), returned)
                if returned or throws:
                    stop.assert_not_called()
                else:
                    stop.assert_called_once_with("ENHANCE")
                self.assertIsNone(tracker.session.pending_enhancement)
                self.assertEqual(tracker.state.paidIndex, int(spent))
                self.assertEqual(tracker.state.coins, balance if balance is not None else 410)
                if not spent:
                    self.assertEqual(tracker.state, before)

if __name__ == "__main__":
    unittest.main()
