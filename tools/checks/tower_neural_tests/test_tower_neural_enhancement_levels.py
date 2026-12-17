"""Shop enhancement uses each displayed level for inference and confirmed inventory."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from test_tower_neural_wallet_state import tracker_at_quiz
from custom.climb_tower.climb_tower_potential.context import Parameters
from custom.climb_tower_neural.potential import ModelPotentialHandler
from custom.climb_tower_neural.potential_take import commit_potential_take
from custom.climb_tower_neural.potential_reading import NeuralPotentialContext
from custom.climb_tower_neural.value_model import ValueModel, sim


def enhancement_handler(model, levels):
    tracker = tracker_at_quiz()
    tracker.model = model
    names = ("card_1_0", "card_2_2", "card_3_2")
    held = []
    for role, (name, (old, _)) in enumerate(zip(names, levels), 1):
        item = tracker.identify(name, role=role, rarity="rare")
        held.append(dict(item, level=old))
    tracker.preset_data["initial_inventory"] = held
    tracker.initialize_bag_inventory()
    state = replace(tracker.state, phase="SHOP")
    tracker._route = replace(tracker.route, state=state)

    params = Parameters(potential_source="enhance", max_refresh_count=0, reserved_coin=0,
        priority_list=[], handler="value_model", environment="tower_8", threshold_coef_str="0",
        threshold_decay_str="0", last_consequence="", lang="cn")
    data = NeuralPotentialContext(params, current_coin=10, potential_rarities=["rare"] * len(names))
    screen = Mock(context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)))
    screen.get_potentials_rarity.return_value = data.potential_rarities
    screen.get_current_coin.return_value = data.current_coin
    screen.get_selected_potential_index.return_value = 0
    screen.get_recommended_potential.return_value = []
    screen.get_potential_name.side_effect = names
    screen.get_potential_level.side_effect = levels
    runtime = SimpleNamespace(model=model, session=tracker.session, require_tracker=lambda: tracker, pending_take=None,
                              decision_context=lambda kind, payload: dict(payload, kind=kind))
    return ModelPotentialHandler(screen, data, runtime), tracker


class TowerNeuralEnhancementLevelTests(unittest.TestCase):
    def test_observed_levels_reach_model_and_confirmed_take(self):
        model = ValueModel()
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
                handler.runtime.require_tracker().open_page(handler.data)
                selected = handler.choose_potential()

                self.assertEqual(tuple(card[4:6] for card in tracker.state.offer), levels)
                self.assertEqual(tracker.state.eBel, sim._enhance_posterior(prior, bonus))
                actions = tuple(row.action for row in tracker.last_decision.values)
                repeated = model.decide(tracker.state, actions, tracker.preset)
                self.assertEqual(tracker.last_decision.values, repeated.values)
                self.assertEqual(selected.index + 1, repeated.selected.action.index)

                handler.cache_potential_data(selected)
                self.assertEqual(tracker.holdings.levels(), before)
                pending = handler.runtime.pending_take
                checkout = SimpleNamespace(reward_taken=False)
                tracker.session.pending_enhancement = checkout
                handler.runtime.collector = Mock()
                self.assertFalse(commit_potential_take(handler.runtime, pending))
                self.assertFalse(checkout.reward_taken)
                pending.evidence["take_confirmation"] = "potential_cards_changed"
                self.assertTrue(commit_potential_take(handler.runtime, pending))
                self.assertFalse(commit_potential_take(handler.runtime, pending))
                self.assertTrue(checkout.reward_taken)
                handler.runtime.collector.selection_confirmed.assert_called_once_with("potential_page_transition")
                item = tracker.identify(selected.name, role=selected.trekker.index + 1, rarity=selected.rarity)
                expected = before.copy()
                expected[item["role"], item["identity"]] = levels[selected.index][1]
                self.assertEqual(tracker.holdings.levels(), expected)
                self.assertEqual(tracker.state.H, tuple(
                    (role, quality, target, selected.new_level if role == item["role"] else level, count)
                    for role, quality, target, level, count in held_before))
