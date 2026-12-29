"""Shelf selection and purchase confirmation each allow a single Pipeline retry."""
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
    DRINK_PURCHASE_NODE, DRINK_RETRY_NODE, ShopItemPrice, purchase_override,
)


class PurchaseRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pipeline = ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_neural_shop.json"
        cls.nodes = jsonc.loads(pipeline.read_text(encoding="utf-8"))

    def test_confirmation_retries_once_then_only_waits_for_the_chosen_reward(self):
        nodes = self.nodes
        shop = "星塔_神经网络_商店_"
        anchor = shop + "购买奖励"
        reward = "[Anchor]" + anchor
        retry = shop + "确认购买补点"
        wait, check = retry + "等待", retry + "复核"
        self.assertEqual(nodes[shop + "特饮确认购买"]["post_delay"], nodes[shop + "强化首点"]["post_delay"])
        for kind, target in (("特饮", "星塔_节点_进入潜能选择_agent"), ("音符", shop + "读取音符奖励")):
            confirm = nodes[shop + kind + "确认购买"]
            self.assertEqual(nodes[shop + "购买" + kind]["post_delay"], 450)
            self.assertEqual(confirm["anchor"][anchor], target)
            self.assertEqual(confirm["next"], [reward, wait])
            self.assertEqual(nodes[retry]["recognition"], confirm["recognition"])
        for step, delay, child in ((wait, 1000, check), (check, 2000, retry)):
            self.assertEqual(nodes[step]["action"]["type"], "DoNothing")
            self.assertEqual(nodes[step]["post_delay"], delay)
            self.assertEqual(nodes[step]["next"], [reward, child])
        self.assertEqual(nodes[retry]["action"]["type"], "Click")
        self.assertEqual(nodes[retry]["next"], [reward])

    def test_retry_is_single_and_needs_the_shelf_with_the_old_balance(self):
        item = SimpleNamespace(grid_num=1, price=50,
                               internal_name="potential_drink", quantity=1)
        override = purchase_override(item, DRINK_RETRY_NODE, before_coin=100)
        nodes = self.nodes
        first = nodes[DRINK_PURCHASE_NODE]
        confirm = "星塔_神经网络_商店_特饮确认购买"
        wait_node = DRINK_RETRY_NODE + "等待"
        wait = nodes[wait_node]
        retry = nodes[DRINK_RETRY_NODE]
        self.assertEqual(first["next"], [confirm, wait_node])
        self.assertEqual(first["on_error"], first["next"])
        recheck = DRINK_RETRY_NODE + "复核"
        self.assertEqual(wait["next"], [confirm, recheck])
        self.assertEqual(nodes[recheck]["recognition"]["param"]["all_of"], [wait_node])
        self.assertEqual(wait["recognition"]["param"]["all_of"], [DRINK_RETRY_NODE])
        self.assertEqual(wait["action"]["type"], "DoNothing")
        self.assertEqual(wait["post_delay"] + nodes[recheck]["post_delay"], 3000)
        self.assertEqual(nodes[recheck]["next"], [confirm, DRINK_RETRY_NODE])
        self.assertEqual(retry["post_delay"], 450)
        self.assertEqual(retry["next"], [confirm])
        self.assertNotIn("on_error", retry)
        params = override[DRINK_RETRY_NODE]["recognition"]["param"]["custom_recognition_param"]
        argv = SimpleNamespace(custom_recognition_param=json.dumps(params), image=object())
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
                                  run_recognition=Mock(return_value=SimpleNamespace(hit=True)))
        with patch("custom.climb_tower_neural.shop_ui.purchase.ShopInteractor") as factory:
            self.assertIsNone(ShopItemPrice(None).analyze(context, argv))
            factory.assert_not_called()
        screen = Mock()
        screen.get_current_coin.return_value = 100
        screen.read_item_price.return_value = 50, [12, 22, 10, 10]
        with patch("custom.climb_tower_neural.shop_ui.purchase.classify", return_value="shop"), \
                patch("custom.climb_tower_neural.shop_ui.purchase.ShopInteractor", return_value=screen):
            self.assertEqual(ShopItemPrice(None).analyze(context, argv).box, [12, 22, 10, 10])
            screen.get_current_coin.return_value = 50
            self.assertIsNone(ShopItemPrice(None).analyze(context, argv))
        screen.read_item_price.assert_called_once()


if __name__ == "__main__":
    unittest.main()
