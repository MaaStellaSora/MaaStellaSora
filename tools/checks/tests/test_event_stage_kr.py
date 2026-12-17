"""验证韩服活动推图与活动挑战的识别区域和选关顺序。"""

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from maa.define import OCRResult

from tools.checks.check_i18n import load_json

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
with patch("maa.agent.agent_server.AgentServer.custom_action", side_effect=lambda name: lambda cls: cls), \
        patch("maa.agent.agent_server.AgentServer.custom_recognition", side_effect=lambda name: lambda cls: cls):
    from custom.event_stage_auto_pushing import EventStageAutoPushingStageSelection, STAGE_RECOGNITION_NODE

ACTIVITY = ROOT / "assets/resource/kr/pipeline/activity"
EVENT = load_json(ACTIVITY / "event_stage_auto_pushing.json")
CHALLENGE = load_json(ACTIVITY / "activity_challenge.json")
SINGLE = "__活动_识别单按钮出发"
LOCATE = "活动自动推图_定位出发"


def accepts(param, text):
    return any(re.search(pattern, text) for pattern in param["expected"])


def contains(roi, x, y):
    left, top, width, height = roi
    return left <= x < left + width and top <= y < top + height


class KoreanEventStageTests(unittest.TestCase):
    def test_open_event_retries_only_after_confirming_home(self):
        opening = load_json(ACTIVITY.parent / "common/event.json")["活动_打开活动"]
        self.assertEqual(opening["next"], ["活动_活动界面", "活动_核实处于主页"])
        self.assertEqual(opening["max_hit"], 3)

    def test_stage_scan_excludes_panel_and_advances_in_numeric_order(self):
        # 实机日志中右侧标题「2-6」被截断为「2-0」。地图关卡还需按数字而非字典序排列。
        labels = [("2-0", 862, 90), ("2-10", 682, 400), ("2-9", 465, 306),
                  ("2-5", 32, 306), ("보상 2-1", 880, 310)]
        param = EVENT[STAGE_RECOGNITION_NODE]["recognition"]["param"]
        candidates = [OCRResult(text=text, box=[x, y, 37, 21], score=0.99)
                      for text, x, y in labels if contains(param["roi"], x, y) and accepts(param, text)]
        args = SimpleNamespace(node_name="活动自动推图_选择关卡", image=object())
        context = Mock()
        context.run_recognition.return_value = SimpleNamespace(all_results=candidates, filtered_results=candidates)
        state = {args.node_name: {"attach": {"minimum_stage": None}}}
        context.get_node_data.side_effect = state.get
        context.override_pipeline.side_effect = state.update
        selector = EventStageAutoPushingStageSelection()
        for stage in ("2-5", "2-9", "2-10"):
            self.assertEqual(selector.analyze(context, args).detail["stage"], stage)
        self.assertIsNone(selector.analyze(context, args).box)
        self.assertEqual(context.override_pipeline.call_count, 3)

    def test_both_departure_layouts_keep_the_quick_battle_anchor(self):
        layouts = EVENT[LOCATE]["recognition"]["param"]["any_of"]
        double = layouts[0]["recognition"]["param"]
        single = load_json(ACTIVITY / "activity.json")[SINGLE]["recognition"]["param"]
        self.assertIn(SINGLE, layouts)
        self.assertIn("__活动自动推图_识别出发", layouts)
        for param, center in ((double, 1118), (single, 1049)):
            self.assertTrue(contains(param["roi"], center, 661))
            self.assertTrue(param["only_rec"])
            for text in ("출 발", "출발"):
                self.assertTrue(accepts(param, text))
            self.assertFalse(accepts(param, "빠른 전투"))
        fast = EVENT["__活动自动推图_识别快速战斗"]["recognition"]["param"]
        self.assertEqual(fast["roi"], LOCATE)
        self.assertTrue(accepts(fast, "빠른 전투"))

    def test_zero_cost_requires_the_whole_number(self):
        condition = EVENT["__活动自动推图_识别干劲消耗为0"]["recognition"]["param"]
        icon, reader = condition["all_of"]
        param = reader["recognition"]["param"]
        self.assertEqual(param["roi"], icon)
        self.assertNotIn("model", param)
        self.assertNotIn("replace", param)
        # Windows 实机：图标宽 18 像素。框内必须同时包含「30」的两位，不能只截到末尾的 0。
        dx, dy, dw, dh = param["roi_offset"]
        self.assertTrue(contains([1179 + dx, 623 + dy, 18 + dw, 22 + dh], 1204, 634))
        self.assertTrue(contains([1179 + dx, 623 + dy, 18 + dw, 22 + dh], 1215, 634))
        self.assertTrue(param["only_rec"])
        self.assertTrue(accepts(param, "0"))
        for text in ("이", "10", "30", "30/0", "0.5", ""):
            self.assertFalse(accepts(param, text), text)

    def test_challenge_waits_for_departure_without_reselecting(self):
        stage = CHALLENGE["活动挑战_识别可选关卡"]["recognition"]["param"]
        self.assertFalse(contains(stage["roi"], 862, 90))
        self.assertTrue(accepts(stage, "2-6"))
        self.assertFalse(accepts(stage, "12-6"))
        self.assertFalse(accepts(stage, "보상 2-1"))
        self.assertEqual(CHALLENGE["活动挑战_随机选择关卡"]["next"], ["活动挑战_出发"])
        choices = CHALLENGE["活动挑战_出发"]["recognition"]["param"]["any_of"]
        self.assertIn(SINGLE, choices)
        self.assertTrue(any(contains(item["recognition"]["param"]["roi"], 1050, 625)
                            for item in choices if isinstance(item, dict)))
