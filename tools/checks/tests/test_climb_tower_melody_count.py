"""设了音符目标后，背包顶栏从单个数字变成“持有/目标”，只取持有数。"""
from pathlib import Path
import re
import unittest

import jsonc


ROOT = Path(__file__).resolve().parents[3]
BAG = ROOT / "assets/resource/base/pipeline/climb_tower/climb_tower_agent_sub_bag.json"


class MelodyCountTests(unittest.TestCase):
    def test_target_display_keeps_only_the_held_count(self):
        node = jsonc.loads(BAG.read_text(encoding="utf-8"))["星塔_背包_识别音符数量_agent"]

        def clean(text):
            for pattern, replacement in node["recognition"]["param"]["replace"]:
                text = re.sub(pattern, replacement, text)
            return text

        self.assertEqual([clean(text) for text in ("8", "6/30", "27/75")], ["8", "6", "27"])


if __name__ == "__main__":
    unittest.main()
