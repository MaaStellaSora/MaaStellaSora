"""验证韩服活动推图与活动挑战的识别区域和选关顺序。"""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from maa.define import OCRResult

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
with patch("maa.agent.agent_server.AgentServer.custom_action", side_effect=lambda name: lambda cls: cls), \
        patch("maa.agent.agent_server.AgentServer.custom_recognition", side_effect=lambda name: lambda cls: cls):
    from custom.event_stage_auto_pushing import EventStageAutoPushingStageSelection, STAGE_RECOGNITION_NODE

SINGLE = "__活动_识别单按钮出发"
LOCATE = "活动自动推图_定位出发"
FALLBACK = "__活动自动推图_识别出发"
FAST = "__活动自动推图_识别快速战斗"
ZERO = "__活动自动推图_识别干劲消耗为0"
HOME = "活动_核实处于主页"
MARKER = "通用_主页标记"


def load_nodes():
    # 使用实际叠加结果检查继承的 roi_offset 和主页条件。Resource 与 AgentServer 需要分进程。
    command = """
import json, sys
from pathlib import Path
from maa.resource import Resource
from maa.tasker import Tasker, LoggingLevelEnum
Tasker.set_stdout_level(LoggingLevelEnum.Off)
resource = Resource()
resource.use_cpu()
for layer in ("base", "kr", "windows"):
    if not resource.post_bundle(Path(sys.argv[1]) / layer).wait().status.succeeded:
        raise RuntimeError(layer)
print(json.dumps({name: resource.get_node_data(name) for name in sys.argv[2:]}))
"""
    names = [SINGLE, LOCATE, FALLBACK, FAST, ZERO, HOME, MARKER, STAGE_RECOGNITION_NODE,
             "活动_打开活动", "活动自动推图_已通关", "活动自动推图_未通关", "活动挑战_识别可选关卡",
             "活动挑战_随机选择关卡", "活动挑战_出发"]
    out = subprocess.check_output([sys.executable, "-c", command, ROOT / "assets/resource", *names], timeout=60)
    return json.loads(out.splitlines()[-1])


def accepts(param, text):
    return any(re.search(pattern, text) for pattern in param["expected"])


def contains(roi, x, y):
    left, top, width, height = roi
    return left <= x < left + width and top <= y < top + height


class KoreanEventStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = load_nodes()

    def next_names(self, node):
        return [n["name"] for n in self.nodes[node]["next"]]

    def test_open_event_retries_only_after_confirming_home(self):
        self.assertEqual(self.next_names("活动_打开活动"), ["活动_活动界面", HOME])
        self.assertEqual(self.nodes["活动_打开活动"]["max_hit"], 5)
        guard = self.nodes[HOME]["recognition"]
        self.assertEqual(guard["type"], "And")
        self.assertEqual(guard["param"]["all_of"], [MARKER])
        self.assertEqual(self.next_names(HOME), ["活动_打开活动"])
        marker = self.nodes[MARKER]["recognition"]
        self.assertEqual(marker["type"], "TemplateMatch")
        self.assertIn("menu.png", marker["param"]["template"])

    def test_stage_scan_excludes_panel_and_advances_in_numeric_order(self):
        # 实机日志中右侧标题「2-6」被截断为「2-0」。地图关卡还需按数字而非字典序排列。
        labels = [("2-0", 862, 90), ("2-10", 682, 400), ("2-9", 465, 306),
                  ("2-5", 32, 306), ("보상 2-1", 880, 310)]
        param = self.nodes[STAGE_RECOGNITION_NODE]["recognition"]["param"]
        candidates = [OCRResult(text=text, box=[x, y, 37, 21], score=0.99)
                      for text, x, y in labels if contains(param["roi"], x, y) and accepts(param, text)]
        args = SimpleNamespace(node_name="活动自动推图_选择关卡", image=object())
        context = Mock()
        context.run_recognition.return_value = SimpleNamespace(all_results=candidates, filtered_results=candidates)
        state = {args.node_name: {"attach": {"minimum_stage": None}}}
        context.get_node_data.side_effect = state.get
        context.override_pipeline.side_effect = state.update
        selector = EventStageAutoPushingStageSelection()
        for stage, x, y in [("2-5", 32, 306), ("2-9", 465, 306), ("2-10", 682, 400)]:
            selected = selector.analyze(context, args)
            self.assertEqual(selected.detail["stage"], stage)
            self.assertEqual(list(selected.box), [x, y, 37, 21])
        self.assertIsNone(selector.analyze(context, args).box)
        self.assertEqual(context.override_pipeline.call_count, 3)

    def assert_departure(self, param, x, y):
        self.assertTrue(contains(param["roi"], x, y))
        for text in ("출 발", "출발"):
            self.assertTrue(accepts(param, text))
        for text in ("빠른 전투", "도전", "확인"):
            self.assertFalse(accepts(param, text))

    def test_both_departure_layouts_and_fallback(self):
        layouts = self.nodes[LOCATE]["recognition"]["param"]["any_of"]
        self.assertEqual(layouts[1:], [SINGLE, FALLBACK])
        double = layouts[0]["recognition"]["param"]
        single = self.nodes[SINGLE]["recognition"]["param"]
        for param, center in ((double, 1118), (single, 1049)):
            self.assertTrue(param["only_rec"])
            self.assert_departure(param, center, 661)
        self.assert_departure(self.nodes[FALLBACK]["recognition"]["param"], 1118, 661)
        action = self.nodes["活动自动推图_未通关"]["action"]
        self.assertEqual(action["type"], "Click")
        self.assertEqual(action["param"]["target"], LOCATE)

    def test_quick_battle_covers_the_label_left_of_departure(self):
        # 实机「빠른 전투」框为 [880, 647, 85, 27]。继承 base 偏移后才是最终识别区域。
        double = self.nodes[LOCATE]["recognition"]["param"]["any_of"][0]["recognition"]["param"]
        fast = self.nodes[FAST]["recognition"]["param"]
        self.assertEqual(fast["roi"], LOCATE)
        roi = [a + b for a, b in zip(double["roi"], fast["roi_offset"], strict=True)]
        self.assertTrue(contains(roi, 880, 647))
        self.assertTrue(contains(roi, 964, 673))
        self.assertFalse(contains(roi, 1118, 661))
        self.assertTrue(accepts(fast, "빠른 전투"))
        self.assertFalse(accepts(fast, "출발"))
        cleared = self.nodes["活动自动推图_已通关"]["recognition"]
        self.assertEqual(cleared["type"], "Or")
        self.assertEqual(cleared["param"]["any_of"], [FAST, ZERO])
        self.assertEqual(self.next_names(LOCATE), ["活动自动推图_已通关", "活动自动推图_未通关"])

    def test_zero_cost_requires_the_whole_number(self):
        condition = self.nodes[ZERO]["recognition"]["param"]
        icon, reader = condition["all_of"]
        param = reader["recognition"]["param"]
        self.assertEqual(param["roi"], icon)
        self.assertFalse(param.get("model"))
        self.assertFalse(param.get("replace"))
        # Windows 实机：图标宽 18 像素。框内必须同时包含「30」的两位，不能只截到末尾的 0。
        dx, dy, dw, dh = param["roi_offset"]
        self.assertTrue(contains([1179 + dx, 623 + dy, 18 + dw, 22 + dh], 1204, 634))
        self.assertTrue(contains([1179 + dx, 623 + dy, 18 + dw, 22 + dh], 1215, 634))
        self.assertTrue(param["only_rec"])
        self.assertTrue(accepts(param, "0"))
        for text in ("이", "10", "30", "30/0", "0.5", ""):
            self.assertFalse(accepts(param, text), text)

    def test_challenge_waits_for_departure_without_reselecting(self):
        stage = self.nodes["活动挑战_识别可选关卡"]["recognition"]["param"]
        self.assertFalse(contains(stage["roi"], 862, 90))
        self.assertTrue(accepts(stage, "2-6"))
        self.assertFalse(accepts(stage, "12-6"))
        self.assertFalse(accepts(stage, "보상 2-1"))
        self.assertEqual(self.next_names("活动挑战_随机选择关卡"), ["活动挑战_出发"])
        choices = self.nodes["活动挑战_出发"]["recognition"]["param"]["any_of"]
        self.assertEqual(choices[0], SINGLE)
        self.assert_departure(self.nodes[SINGLE]["recognition"]["param"], 1049, 661)
        self.assert_departure(choices[1]["recognition"]["param"], 1050, 625)
