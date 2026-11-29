"""Evidence that corrects provisional bag identities."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural import potential


def card(name, target, old=0):
    return SimpleNamespace(name=name, rarity="common", core=False, old_level=old,
                           recommended=True, recommended_level=target, selected=False,
                           layout=SimpleNamespace(trekker_roi=[0, 0, 40, 40]))


class ProvisionalIdentityTests(unittest.TestCase):
    def test_clear_upgrade_transfers_an_inferred_holding_and_restores_its_value(self):
        from test_tower_neural_wallet_state import tracker_at_quiz
        from custom.climb_tower_neural.observation import ObservationTracker
        from custom.climb_tower_neural.value_model import replace, sim

        base = tracker_at_quiz()
        member = base.preset_data["party"][0]
        member["local_potential_catalogue"] = True
        for index, item in enumerate(member["targets"]):
            item.update(local_identity=f"local:{index}", provisional=True, bag_display_index=index,
                        name_ja_jp="Unreadable", name_confirmed=False)
            item.pop("potential_id")
        member["targets"][3]["target_level"] = 2
        member["targets"][5]["target_level"] = 0
        state = ObservationTracker(base.root, dict(name="holding-correction", party=base.preset_data["party"]),
                                   Mock(), base.model)
        state.observe_route("CORE", 480)
        state.state = replace(state.state, phase="ADVANCE")

        def open_cards(readings, source):
            for index, reading in enumerate(readings):
                reading.index, reading.new_level = index, 2 if reading.old_level == 0 else 3
            resolved = potential._resolve_potential_items(Mock(), state, readings, 0, single_role=True)
            state.open_page(SimpleNamespace(params=SimpleNamespace(potential_source=source),
                current_coin=480, potentials=readings, resolved_items=resolved,
                core_potential=False, level_upped=False, refresh_count=0))
            return readings[0]

        first = open_cards([card("Unreadable", -1), card("Unreadable", -1), card("Unreadable", 0)], "default")
        state.selected(first)
        state.close_potential_page()
        state.state = replace(state.state, phase="SHOP")
        upgrade = open_cards([card("Unreadable", 6, 2)], "enhance")
        self.assertEqual(state.identity_levels, {(1, "local:4"): 2})
        self.assertEqual(sim.score(sim._select(state.state, 1)) - sim.score(state.state), 1)
        state.selected(upgrade)
        self.assertEqual(state.state.H, ((1, 2, 6, 3, 1),))
        self.assertIn("local:3", state.identity_pools.slots[1])
