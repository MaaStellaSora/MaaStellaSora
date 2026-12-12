"""An ignored drink click gets one retry, before any purchase is charged."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jsonc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))

from custom.climb_tower_neural.shop_ui.purchase import (
    DRINK_PURCHASE_NODE, DRINK_RETRY_NODE, DRINK_RETRY_WAIT_NODE, ShopItemPrice, drink_purchase_override,
)


class DrinkRetryTests(unittest.TestCase):
    def test_retry_is_single_with_modal_priority_and_no_second_charge(self):
        item = SimpleNamespace(price_roi=[10, 20, 30, 40], price=50,
                               internal_name="potential_drink", quantity=1)
        override = drink_purchase_override(item, 100)
        pipeline = ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_shop.json"
        nodes = jsonc.loads(pipeline.read_text(encoding="utf-8"))
        first = nodes[DRINK_PURCHASE_NODE]
        confirm = "星塔_神经网络_商店_特饮确认购买"
        wait = nodes[DRINK_RETRY_WAIT_NODE]
        retry = nodes[DRINK_RETRY_NODE]
        self.assertEqual(first["next"], [confirm, DRINK_RETRY_WAIT_NODE])
        self.assertEqual(wait["recognition"]["param"]["all_of"], [DRINK_RETRY_NODE])
        self.assertEqual(wait["action"]["type"], "DoNothing")
        self.assertEqual(wait["post_delay"], 3000)
        self.assertEqual(wait["next"], [confirm, DRINK_RETRY_NODE])
        self.assertEqual(retry["next"], [confirm])
        self.assertNotIn("on_error", retry)
        params = override[DRINK_RETRY_NODE]["recognition"]["param"]["custom_recognition_param"]
        argv = SimpleNamespace(custom_recognition_param=json.dumps(params), image=object())
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                                  run_recognition=Mock(return_value=SimpleNamespace(hit=True)))
        with patch("custom.climb_tower_neural.shop_ui.interactor.ShopInteractor") as factory:
            self.assertIsNone(ShopItemPrice().analyze(context, argv))
            factory.assert_not_called()
        screen = Mock()
        screen.get_current_coin.return_value = 100
        screen.read_item_price.return_value = 50, [12, 22, 10, 10]
        with patch("custom.climb_tower_neural.pages.classify", return_value="shop"), \
                patch("custom.climb_tower_neural.shop_ui.interactor.ShopInteractor", return_value=screen):
            self.assertEqual(ShopItemPrice().analyze(context, argv).box, [12, 22, 10, 10])
            screen.get_current_coin.return_value = 50
            self.assertIsNone(ShopItemPrice().analyze(context, argv))
        screen.read_item_price.assert_called_once()


if __name__ == "__main__":
    unittest.main()
