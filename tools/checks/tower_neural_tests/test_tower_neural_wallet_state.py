"""Event reward wallets preserve uncertainty in the next draw's route."""
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from tower_temp_directory import TowerTempDirectory


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from tower_model_fixtures import page, tracker_at_quiz
from custom.climb_tower_neural.potential_holdings import PotentialObservationIncomplete
from custom.climb_tower_neural.potential_take import PendingPotentialTake, commit_potential_take
from custom.climb_tower_neural import sampling_data
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop_drink_purchase import DrinkPurchase
from custom.climb_tower_neural.shop_ui.context import Item
from custom.climb_tower_neural.critic.environment import sim


def select_quiz(tracker):
    preview = tracker.preview_event_route(None, observed_event=116)
    return preview.route.selected_event(116, 11603), preview.forecast


def finish_quiz_reward(tracker):
    tracker.commit_event_route(*select_quiz(tracker))
    reward = page(tracker, 480, "rare")
    tracker.open_page(reward)
    tracker.selected(reward.potentials[0])


class TowerNeuralWalletStateTests(unittest.TestCase):
    def test_guaranteed_event_card_survives_level_banner_and_refresh(self):
        tracker = tracker_at_quiz()
        state = replace(tracker.state, node=18, floor=8, coins=1340)
        tracker._route = replace(tracker.route, state=state, candidates=((18, state.k, state.cBel, Fraction(1)),))
        preview = tracker.preview_event_route(1340, observed_event=115)
        tracker.commit_event_route(preview.route.selected_event(115, 11503), preview.forecast)
        reward = page(tracker, 1340, "common")
        reward.level_upped = True
        random_reward = preview.route.selected_event(106, 10601)
        self.assertEqual(random_reward.reward_source(reward), "event")
        self.assertEqual(replace(random_reward, coins_uncertain=True).reward_source(reward), "level_up")
        self.assertEqual(random_reward.reward_source(page(tracker, 1420, "rare")), "unknown")
        reward.reward_source = tracker.route.reward_source(reward)
        self.assertEqual(reward.reward_source, "event")
        tracker.open_page(reward)
        self.assertTrue(tracker.decision_route_ready)
        self.assertEqual((tracker.state.node, tracker.state.floor), (19, 9))
        reward.refresh_count = 1
        reward.current_coin -= 40
        tracker.open_page(reward)
        self.assertTrue(tracker.event_reward_page)
        self.assertTrue(tracker.decision_route_ready)
        self.assertEqual((tracker.state.node, tracker.state.floor), (19, 9))
        tracker.selected(reward.potentials[0])
        self.assertFalse(tracker.event_reward_page)

    def test_repeated_event_121_counts_once_and_reward_updates_counters(self):
        tracker = tracker_at_quiz()
        tracker._route = replace(tracker.route, state=replace(tracker.state, seen=(105,), h=9, Q=True))
        for oid in (0, 12102):
            preview = tracker.preview_event_route(480, observed_event=121)
            shown = preview.route.displayed_event(121, (oid,))
            self.assertEqual((shown.state.eventId, shown.state.eventOptions, shown.state.seen),
                             (121, (oid, 0) if oid else (0,), (105, 121)))
            tracker.commit_event_route(shown.selected_event(121, oid), preview.forecast)
            self.assertEqual(tracker.state.seen, (105, 121))

        reward = page(tracker, 480, "rare")
        reward.level_upped = True
        reward.potentials[0].new_level = 3
        tracker.open_page(reward)
        self.assertTrue(tracker.event_reward_page)
        self.assertEqual((tracker.state.P, tracker.state.Q, tracker.state.h), (False, False, 9))
        tracker.selected(reward.potentials[0])
        self.assertEqual(tracker.state.h, 10)

        natural = page(tracker, 560, "common")
        natural.potentials[0].new_level = 2
        tracker.open_page(natural)
        self.assertEqual((tracker.state.node, tracker.state.k, tracker.state.seen), (7, 1, (105, 121)))
        self.assertEqual((tracker.state.P, tracker.state.Q, tracker.state.h), (False, False, 10))

    def test_unexplained_wallet_keeps_unique_next_route_usable(self):
        states = []
        for recording in (True, False):
            with self.subTest(recording=recording), TowerTempDirectory() as directory:
                collector = sampling_data.SamplingCollector(Path(directory), Mock())
                collector.begin_task("cn", recording=recording)
                collector.start_intent("start", collector.session.prepare_run())
                collector.confirm_start("entered")
                tracker = tracker_at_quiz(collector=collector)
                finish_quiz_reward(tracker)
                tracker.open_page(page(tracker, 570, "common"))
                self.assertEqual((tracker.state.floor, tracker.state.node, tracker.state.coins), (3, 7, 570))
                self.assertFalse(tracker.route.estimated)
                self.assertTrue(tracker.decision_route_ready)
                self.assertEqual(tracker.route.source_basis, "route_recovery_estimate")
                self.assertEqual(tracker.state.cBel, ((0, 2, Fraction(39, 100)), (1, 0, Fraction(61, 100))))
                states.append((tracker.state, tracker.route.candidates))
        self.assertEqual(states[0], states[1])

    def test_drink_reward_commits_stock_once_and_holding_only_after_take(self):
        tracker = tracker_at_quiz()
        state = replace(tracker.state, phase="SHOP", coins=410, stock=((2, 0, 0), (0, 0, 0)))
        tracker._route = replace(tracker.route, state=state)
        item = Item(grid_num=1, internal_name="potential_drink", price=100)
        session = RunSession()
        session.observe_shelf([item], shop_visit_id="shop")
        purchase = DrinkPurchase(session, session.shelf_snapshot().item(1), "buy", "drink")
        session.pending_drink_purchase = purchase
        invalid = page(tracker, 310, "rare", source="drink")
        invalid.potentials[0].old_level = 1  # The run does not hold this card yet.
        with self.assertRaises(PotentialObservationIncomplete):
            tracker.open_page(invalid, drink=purchase)
        self.assertFalse(session.shelf_snapshot().item(1).bought)
        self.assertFalse(purchase.committed)
        self.assertEqual(tracker.state.stock, ((2, 0, 0), (0, 0, 0)))

        reward = page(tracker, 310, "rare", source="drink")
        tracker._route = replace(tracker.route, state=replace(tracker.state, stock=sim.EMPTY_STOCK))
        with self.assertRaisesRegex(ValueError, "没有对应的在售库存"):
            tracker.open_page(reward, drink=purchase)
        self.assertEqual((tracker.state.coins, tracker.state.phase, tracker.state.offer), (310, "SHOP", ()))
        self.assertFalse(purchase.committed)
        self.assertFalse(session.shelf_snapshot().item(1).bought)
        self.assertFalse(tracker.holdings.levels())

        tracker._route = replace(tracker.route, state=replace(tracker.state, stock=((2, 0, 0), (0, 0, 0))))
        tracker.open_page(reward, drink=purchase)
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertTrue(purchase.committed)
        self.assertTrue(session.shelf_snapshot().item(1).bought)
        self.assertFalse(tracker.holdings.levels())
        self.assertFalse(tracker.state.H)

        # A changed wallet bypasses page-key deduplication and exercises the
        # purchase guard when a later reward refresh is read completely.
        refreshed = page(tracker, 290, "rare", source="drink")
        refreshed.refresh_count = 1
        tracker.open_page(refreshed, drink=purchase)
        self.assertEqual(tracker.state.coins, 290)
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertFalse(tracker.holdings.levels())

        pending = PendingPotentialTake(refreshed.potentials[0], refreshed, tracker, page_signature=())
        enhancement = SimpleNamespace(reward_taken=False)
        session.pending_enhancement = enhancement
        session.pending_take = pending
        runtime = SimpleNamespace(session=session, collector=Mock())
        self.assertTrue(commit_potential_take(runtime, pending, "shop_main"))
        self.assertFalse(commit_potential_take(runtime, pending, "shop_main"))
        runtime.collector.selection_confirmed.assert_called_once_with("potential_page_transition")
        self.assertEqual(list(tracker.holdings.levels().values()), [1])
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertEqual(purchase.return_page, "shop_main")
        self.assertFalse(enhancement.reward_taken)
        self.assertIsNone(session.pending_take)


if __name__ == "__main__":
    unittest.main()
