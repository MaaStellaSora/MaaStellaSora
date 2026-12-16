"""Compare observed shops with the same seeded simulator route and shelf."""
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

from test_tower_neural_wallet_state import page, tracker_at_quiz


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.critic.environment import legal_actions, sim
from tower_model_fixtures import heuristic_action, initial_843, sample_latent, step
from custom.climb_tower_neural.observation import ObservationTracker
from custom.climb_tower_neural.route_research import RouteResearchEvidence
from custom.climb_tower_neural.route_state import RouteState
from custom.climb_tower_neural.joint.adapter import prepare_shop
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop import ShopDecision, ShopFlow
from custom.climb_tower_neural.shop_ui.context import Item
from custom.climb_tower_neural.value_model import ValueModel


def replay_shop(seed, ordinal):
    rng = Random(seed)
    state = initial_843()
    latent = sample_latent(state, rng)
    while state.phase != "END":
        action = sim.FORCED_ACTIONS.get(state.phase) or heuristic_action(state)
        following, latent = step(state, action, rng, latent)
        if following.phase == "SHOP_UNSEEN" and following.shopOrdinal == ordinal:
            shelf = sim.advance_to_decision(following, rng, latent)
            return state, following, shelf
        state = following
    raise AssertionError(f"Did not reach shop {ordinal}")


def tracker_from(state):
    tracker = ObservationTracker.__new__(ObservationTracker)
    tracker._route = RouteState(state, ((state.node, state.k, state.cBel, sim.ONE),))
    tracker.route_research, tracker.logger = RouteResearchEvidence(None), Mock()
    tracker.session = RunSession()
    return tracker


class TowerNeuralShopStateTests(unittest.TestCase):
    def test_final_shop_matches_simulator_and_zero_weight_policy(self):
        previous, unseen, expected = replay_shop(7, 4)
        tracker = tracker_from(previous)
        tracker.observe_route("SHOP_UNSEEN", unseen.coins)
        self.assertEqual(tracker.state, unseen)
        items, candidates = [], []
        for drink_type, row in enumerate(expected.stock, 1):
            for price, count in zip(sim.DRINK_PRICES, row):
                for _ in range(count):
                    slot = len(items) + 1
                    items.append(Item(grid_num=slot,
                        internal_name="potential_drink", quantity=1, price=price,
                        trekker_specified=drink_type == 2))
                    candidates.append(sim.Action("BUY", index=slot, price=price))
        candidates.extend(action for action in legal_actions(expected) if action.kind != "BUY")
        tracker.session.observe_shelf(items, shop_visit_id="last")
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

        # Frozen potential-model reference for this shelf at 100 coins.
        decision = ValueModel().decide(replace(menu.state, coins=100))
        self.assertEqual(decision.selected.action.kind, "ENHANCE")
        self.assertEqual(max(decision.values, key=lambda row: row.predicted_value).action.kind, "BUY")
        self.assertAlmostEqual(decision.selected.predicted_value, 0.779244, places=4)
        self.assertAlmostEqual(decision.selected.policy_score, 0.746583, places=4)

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

                def run_enhancement(checkout):
                    state = tracker.state
                    self.assertEqual((state.paidIndex, state.source.returnPhase), (1, "SHOP"))
                    if balance is not None:
                        reward = page(balance, "rare")
                        reward.params.potential_source = "enhance"
                        reward.potentials[0].old_level = 1
                        reward.potentials[0].new_level = 3 if rejected else 2
                        self.assertIs(checkout, tracker.session.pending_enhancement)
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
