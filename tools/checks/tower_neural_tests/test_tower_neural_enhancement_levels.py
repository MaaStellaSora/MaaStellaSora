"""Shop enhancement uses each displayed level for inference and confirmed inventory."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tower_model_fixtures import live_model, tracker_at_quiz
from custom.climb_tower.climb_tower_potential.context import Parameters
from custom.climb_tower_neural.potential import ModelPotentialHandler
from custom.climb_tower_neural.potential_take import commit_potential_take
from custom.climb_tower_neural.potential_reading import NeuralPotentialContext
from custom.climb_tower_neural.session import RunSession
from custom.climb_tower_neural.critic.environment import sim


def enhancement_handler(model, levels):
    tracker = tracker_at_quiz()
    tracker.model = model
    items = [tracker.catalogue[identity] for identity in (100, 202, 302)]
    names = [item["name_ja_jp"] for item in items]
    held = [dict(item, level=old) for item, (old, _) in zip(items, levels)]
    tracker.preset_data["initial_inventory"] = held
    tracker.initialize_bag_inventory()
    state = replace(tracker.state, phase="SHOP")
    tracker._route = replace(tracker.route, state=state)

    params = Parameters(potential_source="enhance", max_refresh_count=0, reserved_coin=0,
        priority_list=[], handler="value_model", environment="tower_8", threshold_coef_str="0",
        threshold_decay_str="0", last_consequence="", lang="cn")
    data = NeuralPotentialContext(params)
    screen = Mock(context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
    screen.check_core_potential.return_value = False
    screen.get_potentials_rarity.return_value = ["rare"] * len(names)
    screen.get_current_coin.return_value = 10
    screen.get_selected_potential_index.return_value = 0
    screen.get_recommended_potential.return_value = []
    screen.get_potential_name.side_effect = names
    screen.get_potential_level.side_effect = levels
    runtime = SimpleNamespace(model=model, session=RunSession(), require_tracker=lambda: tracker)
    return ModelPotentialHandler(screen, data, runtime), tracker


class TowerNeuralEnhancementLevelTests(unittest.TestCase):
    def test_observed_levels_reach_model_and_confirmed_take(self):
        model = live_model()
        cases = (
            (((1, 2), (1, 3), (2, 4)), None),
            (((1, 3), (1, 2), (2, 3)), None),
            (((1, 2), (1, 2), (2, 3)), False),
            (((1, 3), (1, 3), (2, 4)), True),
            (((5, 6), (1, 3), (2, 4)), True),
            (((5, 6), (5, 6), (5, 6)), None),
        )
        for levels, bonus in cases:
            with self.subTest(levels=levels):
                handler, tracker = enhancement_handler(model, levels)
                prior = tracker.state.eBel
                before = tracker.holdings.levels()
                held_before = tracker.state.H
                handler.read_potentials_info()
                handler.screen.get_current_coin.assert_called_once_with()
                handler.screen.get_potentials_rarity.assert_called_once_with(False)
                handler.runtime.require_tracker().open_page(handler.data)
                selected = handler.choose_potential()

                self.assertEqual(tuple(card[4:6] for card in tracker.state.offer), levels)
                self.assertEqual(tracker.state.eBel, sim._enhance_posterior(prior, bonus))
                decided = tracker.decision_output.last_decision
                actions = tuple(row.action for row in decided.values)
                repeated = model.decide(tracker.state, actions)
                self.assertEqual(decided.values, repeated.values)
                self.assertEqual(selected.index + 1, repeated.selected.action.index)

                handler.cache_potential_data(selected)
                self.assertEqual(tracker.holdings.levels(), before)
                session = handler.runtime.session
                pending = session.pending_take
                checkout = SimpleNamespace(reward_taken=False)
                session.pending_enhancement = checkout
                handler.runtime.collector = Mock()
                self.assertTrue(commit_potential_take(handler.runtime, pending, "potential_cards_changed"))
                self.assertFalse(commit_potential_take(handler.runtime, pending, "potential_cards_changed"))
                self.assertTrue(checkout.reward_taken)
                handler.runtime.collector.selection_confirmed.assert_called_once_with("potential_page_transition")
                item = handler.data.bindings[selected.index].item
                expected = before.copy()
                expected[item["role"], item["identity"]] = levels[selected.index][1]
                self.assertEqual(tracker.holdings.levels(), expected)
                self.assertEqual(tracker.state.H, tuple(
                    (role, quality, target, selected.new_level if role == item["role"] else level, count)
                    for role, quality, target, level, count in held_before))
