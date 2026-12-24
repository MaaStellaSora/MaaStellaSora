"""Event reward wallets preserve uncertainty in the next draw's route."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from tower_temp_directory import TowerTempDirectory


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from tower_model_fixtures import validate_state
from tower_preset_fixture import deployment_preset
from custom.climb_tower_neural.observation import ObservationTracker, PotentialObservationIncomplete
from custom.climb_tower_neural.event_policy import EventMenu, EventPolicy
from custom.climb_tower_neural.pages import BY_NAME
from custom.climb_tower_neural.potential_take import PendingPotentialTake, commit_potential_take
from custom.climb_tower_neural import sampling_data
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.shop_drink_purchase import DrinkPurchase
from custom.climb_tower_neural.shop_ui.context import Item
from custom.climb_tower_neural.value_model import ValueModel, replace, sim


def tracker_at_quiz(*, collector=None):
    party = []
    for role in range(1, 4):
        targets = [dict(potential_id=role * 100 + i, name_ja_jp=f"card_{role}_{i}",
                        rarity_class=quality, target_level=level)
                   for i, (quality, level) in enumerate(
                       [("rare", n) for n in (6, 6, 0)]
                       + [("common", n) for n in (6, 6, 6, 0, 0, 0, 0, 0, 0)])]
        party.append(dict(role=role, targets=targets))
    # Construction and all state transitions use the real adapter and simulator;
    # this regression needs no network inference or checkpoint load.
    model = SimpleNamespace(preset=ValueModel.preset, initial=ValueModel.initial, model_id="state-test")
    session = RunSession()
    session.begin_run()
    tracker = ObservationTracker(deployment_preset(name="wallet-state", party=party), Mock(), model,
                                 collector, session=session)
    tracker.observe_route("CORE", 480)
    tracker._route = replace(tracker.route, state=replace(tracker.state, phase="ADVANCE"))
    return tracker


def page(coins, quality):
    index = 0 if quality == "rare" else 3
    card = SimpleNamespace(index=0, name=f"card_1_{index}", rarity=quality, old_level=0,
                           new_level=1, trekker=SimpleNamespace(index=0))
    return SimpleNamespace(params=SimpleNamespace(potential_source="default"),
        current_coin=coins, potentials=[card], core_potential=False,
        level_upped=False, refresh_count=0)


def select_quiz(tracker):
    preview = tracker.preview_event_route(None, observed_event=116)
    return preview.route.selected_event(116, 11603), preview.forecast


def finish_quiz_reward(tracker):
    tracker.commit_event_route(*select_quiz(tracker))
    reward = page(480, "rare")
    tracker.open_page(reward)
    tracker.selected(reward.potentials[0])


class TowerNeuralWalletStateTests(unittest.TestCase):
    def test_guaranteed_event_card_survives_level_banner_and_refresh(self):
        tracker = tracker_at_quiz()
        state = replace(tracker.state, node=18, floor=8, coins=1340)
        tracker._route = replace(tracker.route, state=state, candidates=((18, state.k, state.cBel, Fraction(1)),))
        preview = tracker.preview_event_route(1340, observed_event=115)
        tracker.commit_event_route(preview.route.selected_event(115, 11503), preview.forecast)
        reward = page(1340, "common")
        reward.level_upped = True
        random_reward = preview.route.selected_event(106, 10601)
        self.assertEqual(random_reward.reward_source(reward), "event")
        self.assertEqual(replace(random_reward, coins_uncertain=True).reward_source(reward), "level_up")
        self.assertEqual(random_reward.reward_source(page(1420, "rare")), "unknown")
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

    def test_repeated_event_121_keeps_seen_clean_and_reward_updates_counters(self):
        tracker = tracker_at_quiz()
        tracker._route = replace(tracker.route, state=replace(tracker.state, seen=(105,), h=9, Q=True))
        policy = EventPolicy()
        for oid in (0, 12102):
            preview = tracker.preview_event_route(480, observed_event=121)
            menu = EventMenu(121, {0: oid}, [dict(model_option_id=oid)])
            state = policy.prepare(menu, preview.route.state, 480).state
            self.assertEqual(state.seen, (105,))
            validate_state(state)
            route = replace(preview.route, state=state).selected_event(121, oid)
            tracker.commit_event_route(route, preview.forecast)
            self.assertEqual(tracker.state.seen, (105,))

        reward = page(480, "rare")
        reward.level_upped = True
        reward.potentials[0].new_level = 3
        tracker.open_page(reward)
        self.assertTrue(tracker.event_reward_page)
        self.assertEqual((tracker.state.P, tracker.state.Q, tracker.state.h), (False, False, 9))
        tracker.selected(reward.potentials[0])
        self.assertEqual(tracker.state.h, 10)

        natural = page(560, "common")
        natural.potentials[0].new_level = 2
        tracker.open_page(natural)
        self.assertEqual((tracker.state.node, tracker.state.k, tracker.state.seen), (7, 1, (105,)))
        self.assertEqual((tracker.state.P, tracker.state.Q, tracker.state.h), (False, False, 10))

    def test_unexplained_wallet_keeps_unique_next_route_usable(self):
        states = []
        for recording in (True, False):
            with self.subTest(recording=recording), TowerTempDirectory() as directory:
                collector = sampling_data.SamplingCollector(Path(directory), Mock())
                collector.enabled = recording
                collector.begin_task("cn", "state-test")
                collector.start_intent("start", collector.session.prepare_run())
                collector.confirm_start("entered")
                tracker = tracker_at_quiz(collector=collector)
                finish_quiz_reward(tracker)
                tracker.open_page(page(570, "common"))
                self.assertEqual((tracker.state.floor, tracker.state.node, tracker.state.coins), (3, 7, 570))
                self.assertFalse(tracker.route.estimated)
                self.assertTrue(tracker.decision_route_ready)
                self.assertEqual(tracker.route.source_observation["basis"], "route_recovery_estimate")
                self.assertFalse(tracker.route.source_observation["complete"])
                self.assertEqual(tracker.state.cBel, ((0, 2, Fraction(41, 101)), (1, 0, Fraction(60, 101))))
                states.append((tracker.state, tracker.route.candidates))
        self.assertEqual(states[0], states[1])

    def test_drink_reward_commits_stock_once_and_holding_only_after_take(self):
        tracker = tracker_at_quiz()
        state = replace(tracker.state, phase="SHOP", coins=410, stock=((2, 0, 0), (0, 0, 0)))
        tracker._route = replace(tracker.route, state=state)
        item = Item(grid_num=1, internal_name="potential_drink", price=100)
        session = tracker.session
        session.observe_shelf([item], shop_visit_id="shop")
        purchase = DrinkPurchase(session, session.shelf_snapshot().item(1), "buy", "drink")
        session.pending_drink_purchase = purchase
        invalid = page(310, "rare")
        invalid.params.potential_source = "drink"
        invalid.potentials[0].name = ""
        with self.assertRaises(PotentialObservationIncomplete):
            tracker.open_page(invalid, drink=purchase)
        self.assertFalse(session.shelf_snapshot().item(1).bought)
        self.assertFalse(purchase.committed)
        self.assertEqual(tracker.state.stock, ((2, 0, 0), (0, 0, 0)))

        reward = page(310, "rare")
        reward.params.potential_source = "drink"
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
        refreshed = page(290, "rare")
        refreshed.params.potential_source = "drink"
        refreshed.refresh_count = 1
        tracker.open_page(refreshed, drink=purchase)
        self.assertEqual(tracker.state.coins, 290)
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertEqual(tracker.route.source_observation["purchase_operation_id"], "buy")
        self.assertFalse(tracker.holdings.levels())

        return_page = BY_NAME["shop_main"].node
        pending = PendingPotentialTake(
            potential=refreshed.potentials[0], selected_offset=0, layouts=None,
            tracker=tracker, page_signature=(), data=refreshed, evidence=dict(take_confirmation=return_page))
        enhancement = SimpleNamespace(reward_taken=False)
        session.pending_enhancement = enhancement
        runtime = SimpleNamespace(session=session, pending_take=pending, collector=Mock())
        self.assertTrue(commit_potential_take(runtime, pending))
        self.assertFalse(commit_potential_take(runtime, pending))
        runtime.collector.selection_confirmed.assert_called_once_with("potential_page_transition")
        self.assertEqual(list(tracker.holdings.levels().values()), [1])
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertEqual(purchase.return_page, return_page)
        self.assertFalse(enhancement.reward_taken)
        self.assertIsNone(runtime.pending_take)


if __name__ == "__main__":
    unittest.main()
