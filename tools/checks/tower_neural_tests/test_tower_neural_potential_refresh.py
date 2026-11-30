"""A confirmed refresh updates the model once across callback reentry."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import potential
from custom.climb_tower_neural.agent_callbacks import PotentialRefresh
from custom.climb_tower_neural.critic.environment import sim


class TowerNeuralPotentialRefreshTests(unittest.TestCase):
    def setUp(self):
        self.states = {}
        self.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        self.data = SimpleNamespace(current_coin=1230, refresh_cost=40, refresh_count=2,
            core_potential=False, potential_count=1, potential_rarities=["rare"])
        self.screen = Mock(context=self.context, image="before")
        self.handler = potential.ModelPotentialHandler(self.screen, self.data, SimpleNamespace())
        self.screen.refresh.side_effect = self.refresh
        self.screen.get_current_coin.side_effect = lambda: self.state().get("coin", 1230)
        self.screen.get_potentials_rarity.side_effect = lambda core: self.state().get("rarities", ["rare"])

    def state(self):
        return self.states.get(self.screen.image, {})

    def refresh(self):
        self.screen.image = "first"
        return True

    def test_successful_callback_syncs_wallet_once_and_reentry_does_not_refresh_again(self):
        tracker = SimpleNamespace(state=sim.initial_843())
        runtime = SimpleNamespace(pending_potential_refresh=(self.handler, tracker, False),
            collector=SimpleNamespace(context=lambda context: context), stop_model=Mock())
        self.states["first"] = dict(coin=1190)
        callback = PotentialRefresh(runtime)
        self.assertTrue(callback.run(self.context, None))
        self.assertTrue(callback.run(self.context, None))
        self.assertEqual((tracker.state.coins, self.data.refresh_count), (1190, 3))
        self.screen.refresh.assert_called_once_with()
        runtime.stop_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
