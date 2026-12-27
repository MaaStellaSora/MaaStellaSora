"""新版爬塔韩服 OCR 处理的回归测试。除注明的以外，输入字符串均来自韩服实机日志中的 OCR 结果。"""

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
KR_PIPELINE = ROOT / "assets/resource/kr/pipeline/climb_tower"

# 单测不启动原生 AgentServer 的消息线程；动作逻辑仍使用真实 Python 绑定类型。
with patch("maa.agent.agent_server.AgentServer.custom_action", side_effect=lambda _name: lambda cls: cls), \
        patch("maa.agent.agent_server.AgentServer.custom_recognition", side_effect=lambda _name: lambda cls: cls):
    from custom.climb_tower.climb_tower_shop.main import ShopAction
    from custom.climb_tower.climb_tower_shop.handler import ShopHandler
    from custom.climb_tower.climb_tower_shop.interactor import ShopInteractor
    from custom.climb_tower.climb_tower_event.main import EventRecognition
    from custom.climb_tower.climb_tower_event.models import Choice
    from custom.climb_tower.climb_tower_potential.korean_level import KoreanPotentialInteractor, parse_korean_level
    from custom.climb_tower.climb_tower_potential.main import ChoosePotentialRecognition


def apply_ocr_replacements(text, rules):
    for pattern, value in rules:
        # MaaFramework 的正则替换使用 $1，Python 使用 \g<1>。
        replacement = re.sub(r"\$(\d+)", r"\\g<\1>", value)
        text = re.sub(pattern, replacement, text)
    return text


def kr_replace(file_name, node):
    data = json.loads((KR_PIPELINE / file_name).read_text(encoding="utf-8"))
    return lambda text: apply_ocr_replacements(text, data[node]["recognition"]["param"]["replace"])


class KoreanPotentialLevelTests(unittest.TestCase):
    parse = staticmethod(parse_korean_level)

    def test_new_potential(self):
        # (OCR 文字, 文字宽度) -> (旧等级, 新等级)；「레벨341」为「레벨3+1」的「+」被识别成「4」
        for text, width, expected in [
            ("레벨1", 48, (0, 1)), ("레벨2", 53, (0, 2)), ("레벨3", 52, (0, 3)), ("레벨3", 71, (0, 3)),
            ("레벨1+1", 65, (0, 1)), ("레벨3+1", 71, (0, 3)), ("레벨2+1", 71, (0, 2)),
            ("레벨143", 70, (0, 1)), ("레벨341", 70, (0, 3)),
        ]:
            with self.subTest(text=text, width=width):
                self.assertEqual(self.parse(text, width), expected)

    def test_enhancement(self):
        for text, width, expected in [
            ("레벨4+3→5+3※", 160, (4, 5)),
            ("레벨3+34+3ê", 159, (3, 4)), ("레벨34ㅅ", 116, (3, 4)),
            ("레벨3↓5»", 113, (3, 5)), ("레벨1+3→2+3ê", 157, (1, 2)),
            ("레벨34'소", 114, (3, 4)), ("레벨34'스", 116, (3, 4)),
            ("레벨35스", 112, (3, 5)), ("레벨3大5%스", 116, (3, 5)), ("레벨305'스", 115, (3, 5)), ("레벨35%스", 117, (3, 5)),
            ("레벨46%스", 118, (4, 6)),
            ("레벨1+13+1스", 149, (1, 3)), ("레벨1t121스", 150, (1, 2)), ("레벨1323'스", 157, (1, 2)), ("레벨2131'스", 152, (2, 3)),
        ]:
            with self.subTest(text=text, width=width):
                self.assertEqual(self.parse(text, width), expected)

    def test_text_without_level_is_rejected(self):
        # 卡片位置识别错误，读到了名称或说明
        self.assertEqual(self.parse("약점노출", 83), (-1, -1))
        self.assertEqual(self.parse("의의캐릭터가빛속섬표식물발돔을", 217), (-1, -1))

    def test_constructed_cases(self):
        # 以下为构造的输入（非实机日志），用于覆盖箭头、加成和等级上限
        for text, width, expected in [
            ("레벨143→2+3", 150, (1, 2)),  # 「레벨1+3→2+3」的第一个「+」识别成「4」
            ("레벨14323", 150, (1, 2)),  # 同上且箭头漏掉
            ("레벨3→4", 89, (3, 4)),  # 有箭头时不看宽度
            ("레벨3", 90, (0, 3)),  # 只有一个数字时为新潜能
            ("레벨6131", 150, (-1, -1)),  # 旧等级已达上限
            ("레벨9191", 150, (-1, -1)),  # 超出等级上限
            ("레벨7", 50, (-1, -1)),
            ("피해량3%", 68, (-1, -1)),  # 错读成含数字的技能说明
            ("레벨3 이상 피해 5% 증가", 175, (-1, -1)),
            ("레벨3abc5", 128, (-1, -1)),
            ("레벨12345", 70, (-1, -1)),
            ("레벨3→4→5", 140, (-1, -1)),
            ("35ㅅ", 90, (3, 5)), ("35ㅅ", 89, (-1, -1)), ("35%", 112, (-1, -1)),
            ("35가", 112, (-1, -1)), ("53※", 112, (-1, -1)),
            ("레벨3↓5»", 89, (-1, -1)), ("3↓5»", 113, (-1, -1)), ("레벨5↓3»", 113, (-1, -1)),
            ("34", 35, (-1, -1)),  # 缺少前缀时不能按短行判定为新潜能
            ("레벨1t2", 125, (-1, -1)), ("레벨3+4스", 125, (-1, -1)),
            ("레벨1+3", 140, (-1, -1)),  # 宽行只识别到加成，缺少强化后的等级
        ]:
            with self.subTest(text=text, width=width):
                self.assertEqual(self.parse(text, width), expected)

    def test_server_setting_selects_the_level_reader(self):
        # 同一条纯数字 OCR 输入在不同区服有不同含义，覆盖真实入口的分派。
        rows = [SimpleNamespace(text="341", box=[0, 0, 70, 10])]
        for lang in ("cn", "tw", "en", "jp", "kr"):
            action = ChoosePotentialRecognition()
            with self.subTest(lang=lang), \
                    patch.object(action, "_get_params", return_value=SimpleNamespace(lang=lang)), \
                    patch.object(action, "_preload_data") as preload, patch.object(action, "_load_handler") as load:
                load.return_value.choose_potential.return_value = SimpleNamespace(box=[0, 0, 1, 1])
                action.analyze(Mock(), SimpleNamespace(node_name="星塔_节点_选择潜能_agent"))
                screen = preload.call_args.args[0]
                with patch.object(screen, "_recognize", return_value=rows):
                    self.assertEqual(screen.get_potential_level([0, 0, 70, 10]), (0, 3) if lang == "kr" else (3, 4))

    def test_korean_ocr_without_prefix_and_split_boxes(self):
        interactor = KoreanPotentialInteractor.__new__(KoreanPotentialInteractor)
        for rows, expected in [
            ([SimpleNamespace(text="341", box=[0, 0, 70, 10])], (0, 3)),
            ([SimpleNamespace(text="5", box=[105, 0, 12, 10]),
              SimpleNamespace(text="레벨3", box=[0, 0, 52, 10])], (3, 5)),
            ([], (-1, -1)),
        ]:
            with self.subTest(rows=rows), patch.object(interactor, "_recognize", return_value=rows):
                self.assertEqual(interactor.get_potential_level([0, 0, 150, 30]), expected)

    def test_team_level_requires_the_level_up_message(self):
        file = "climb_tower_agent_sub_potential.json"
        node = "星塔_节点_选择潜能_检测是否升级_agent"
        replace = kr_replace(file, node)
        param = json.loads((KR_PIPELINE / file).read_text(encoding="utf-8"))[node]["recognition"]["param"]
        self.assertEqual(replace("팀 12 레벨 달성!"), "12")
        for unrelated in ["12", "5층", "피해량3%"]:
            self.assertIsNone(re.search(param["expected"][0], replace(unrelated)))

    def test_zero_refresh_cost_is_not_actionable(self):
        data = json.loads((KR_PIPELINE / "climb_tower_agent_sub.json").read_text(encoding="utf-8"))
        pattern = data["星塔_通用_识别刷新花费_agent"]["recognition"]["param"]["expected"][0]
        self.assertIsNone(re.search(pattern, "0"))
        self.assertIsNone(re.search(pattern, "00"))
        self.assertIsNotNone(re.search(pattern, "010"))

    def test_bag_common_potential_badge(self):
        # 用游戏文本中的短标签和完整名称构造输入，排除属性或角色专属潜能。
        data = json.loads((KR_PIPELINE / "climb_tower_agent_sub_bag.json").read_text(encoding="utf-8"))
        pattern = data["星塔_背包_通用潜能标记_agent"]["recognition"]["param"]["expected"][0]
        for badge in ("공용", "공 용", "공용 잠재력"):
            self.assertIsNotNone(re.search(pattern, badge))
        for name in ("속성 잠재력", "전용 잠재력"):
            self.assertIsNone(re.search(pattern, name))


class KoreanShopTests(unittest.TestCase):
    SHOP = "星塔_节点_商店_商店主流程_agent"
    ITEM = "星塔_节点_商店_购物_识别物品内容_agent"
    COST = "星塔_节点_商店_识别强化所需金币_agent"
    PRICE = "星塔_节点_商店_购物_识别物品价格_agent"

    @classmethod
    def setUpClass(cls):
        # AgentServer 无法创建 Resource，使用独立进程读取各区服叠加后的节点。
        command = """
import json, sys
from pathlib import Path
from maa.resource import Resource
from maa.tasker import Tasker, LoggingLevelEnum
Tasker.set_stdout_level(LoggingLevelEnum.Off)
root = Path(sys.argv[1])
nodes = {}
for lang in ("cn", "tw", "en", "jp", "kr"):
    resource = Resource()
    resource.use_cpu()
    for layer in (["base"] if lang == "cn" else ["base", lang]):
        if not resource.post_bundle(root / layer).wait().status.succeeded:
            raise RuntimeError(layer)
    nodes[lang] = {name: resource.get_node_data(name) for name in sys.argv[2:]}
print(json.dumps(nodes))
"""
        output = subprocess.check_output(
            [sys.executable, "-c", command, ROOT / "assets/resource", cls.SHOP, cls.ITEM, cls.COST, cls.PRICE],
            timeout=60,
        )
        cls.nodes = json.loads(output.splitlines()[-1])

    def setUp(self):
        self.context = Mock()
        self.context.get_node_data.side_effect = self.nodes["kr"].get
        self.reader = ShopInteractor(self.context)
        self.handler = ShopHandler(self.reader, ShopAction._init_data(self.context, self.SHOP))

    def replay(self, node, *words):
        # 按 OCR 框分别替换、过滤，原文和过滤结果保持独立。
        recognition = self.nodes["kr"][node]["recognition"]
        self.assertEqual(recognition["type"], "OCR")
        param = recognition["param"]
        raw, filtered = [], []
        for i, word in enumerate(words):
            box = [410 + 90 * i, 380, 85, 30]
            raw.append(OCRResult(box=box, score=0.99, text=word))
            text = apply_ocr_replacements(word, param["replace"])
            if any(re.search(pattern, text) for pattern in param["expected"]):
                filtered.append(OCRResult(box=box, score=0.99, text=text))
        self.context.run_recognition.return_value = SimpleNamespace(all_results=raw, filtered_results=filtered)

    def test_item_name_and_quantity(self):
        # 「체력의소리초15」来自实机日志。其余用例覆盖乘号漏识别、分框及数量缺失。
        roi = self.handler.data.params.item_rois[0]
        for words, expected in [
            (["체력의소리초15"], ("melody_of_stamina", 15)),
            (["체력의소리초1", "5"], ("melody_of_stamina", 15)),
            (["체력의소리", "1", "5"], ("melody_of_stamina", 15)),
            (["체력의소리", "초15"], ("melody_of_stamina", 15)),
            (["물의 소 리 × 5"], ("melody_of_aqua", 5)),
            (["물의", "소리", "5"], ("melody_of_aqua", 5)),
            (["물의소리5"], ("melody_of_aqua", 5)),
            (["집품의소리x15"], ("melody_of_focus", 15)),
            (["행운의소리켰5"], ("melody_of_luck", 5)),
            (["행운의소리", "앙5"], ("melody_of_luck", 5)),
            (["잠재력", "특제 음료"], ("potential_drink", 1)),
            (["물의 소리"], ("melody_of_aqua", 0)),
            (["물의소리제5"], ("melody_of_aqua", 0)),
        ]:
            with self.subTest(words=words):
                self.replay(self.ITEM, *words)
                self.assertEqual(self.handler._get_item_name_and_quantity(roi), expected)
                self.context.run_recognition.assert_called_once_with(
                    self.ITEM, self.reader.image, {self.ITEM: {"recognition": {"param": {"roi": roi["name_roi"]}}}},
                )
                self.context.run_recognition.reset_mock()

    def test_korean_keywords_do_not_match_other_products(self):
        aliases = [(key, re.sub(r"\s+", "", alias))
                   for key, translations in self.handler.data.params.item_translations.items() for alias in translations["kr"]]
        for key, name in aliases:
            with self.subTest(key=key, name=name):
                self.assertTrue(name)
                self.assertEqual({owner for owner, word in aliases if word in name}, {key})

    def test_non_korean_item_parsing(self):
        # 构造其他区服的输入，验证原有的词典和大小写、空格及乘号处理。
        for lang, text in [("cn", "水之音×5"), ("tw", "水之音x5"),
                           ("en", "Melody of Water X 5"), ("jp", "水の音符×5")]:
            with self.subTest(lang=lang):
                self.context.get_node_data.side_effect = self.nodes[lang].get
                handler = ShopHandler(self.reader, ShopAction._init_data(self.context, self.SHOP))
                self.assertEqual(handler._parse_item_name(text), ("melody_of_aqua", 5))

    def test_price(self):
        # 韩服 OCR 会把价格前的金币图标识别成「0」，并把原价和折扣价连在一起（「0200100」= 原价 200、折扣价 100）
        roi = self.handler.data.params.item_rois[0]
        for raw, expected in [
            ("0200", 200), ("0200160", 160), ("0200100", 100), ("0400'", 400), ('"040o"', 400),
            ('090"', 90), ('6%072"', 72), ('09072"', 72), ('O9072"', 72), ('09045"', 45), ("04%0320", 320),
        ]:
            with self.subTest(raw=raw):
                self.replay(self.PRICE, raw)
                self.assertEqual(self.handler._get_item_price(roi), expected)

    def test_enhancement_cost_ignores_icon(self):
        # 费用按钮与潜能选择页的等级文字可能处在同一区域。
        for raw, expected in [
            ("2강화무료이", 0), ("2강화[무료이", 0), ("강화[무료이", 0),
            ("2강화[60이", 60), ("2강화[120이", 120), ("2강화[180이", 180), ("강화180이", 180),
            ("강화(무료+)", 0), ("é 강화(260 )", 260), ("강화", -1),
            ("무료", 0), ("120", 120), ("레벨 2", -1), ("레벨 4→5", -1), ("−4", -1),
        ]:
            with self.subTest(raw=raw):
                self.replay(self.COST, raw)
                self.assertEqual(self.reader.get_enhancement_cost(), expected)
                self.context.run_recognition.assert_called_once_with(self.COST, self.reader.image, {})
                self.context.run_recognition.reset_mock()


class KoreanEventRuleTests(unittest.TestCase):
    rules = json.loads((ROOT / "agent/agent_config/ascension_event_kr.json").read_text(encoding="utf-8"))

    def test_auto_advance_reads_the_entire_label(self):
        # 避免「자동 진행 중」被分成两个框后，前一框误触发已开启的按钮。
        flow = json.loads((KR_PIPELINE / "climb_tower_agent.json").read_text(encoding="utf-8"))
        params = flow["星塔_韩服_开启自动前进_agent"]["recognition"]["param"]
        icon, label = [item["recognition"] for item in params["all_of"]]
        self.assertEqual(icon["type"], "TemplateMatch")
        self.assertTrue(label["param"]["only_rec"])
        pattern = label["param"]["expected"][0]
        self.assertRegex("자동 진행", pattern)
        self.assertNotRegex("자동 진행 중", pattern)

    def test_variable_reward_probability(self):
        # 与其他区服相同，650 币的概率不固定。构造另一项，防止未命中规则时回退到首项而误通过。
        for rate in ("30%", "42.5%", "{0}%", "55％"):
            self.check_choice("赌局", [("A", "30획득"), ("B", f"{rate} 확률로 650 획득")], "B")
        self.check_choice("赌局", [("A", "300획득"), ("B", "42.5%확률로650으획득57.5%확률로200으차감")], "B")
        for amount in ("6501", "65000", "65"):
            self.check_choice("赌局", [("A", f"30% 확률로 {amount} 획득"), ("B", "30획득")], "B")

    def test_logged_events(self):
        cases = [
            ("욕망에충실하다는건어떤걸말하는것같아?", [
                ("과식은금물!", "정답을선택하면랜덤소리10개를획득합니다]"),
                ("현재를줄기자]", "정답을선택하면랜덤소리10개를획득합니다]"),
                ("밤이이렇게늦었는데아직도일한다고?!", "정답을선택하면랜덤소리10개문획득합니다]")], "현재를줄기자]"),
            ("내가가져온물건이야살래?", [
                ("좋아!", "50으소모랜럼소리5개획득"),
                ("난조금만줘도돼", "50%확률로비030%회복50%확률로랜덤소리5개획득")], "난조금만줘도돼"),
            ("멜로디가네운명을어떻게흔들어놓을까?", [
                ("나를일깨워춰", "행운의소리앙5개획득"), ("나를일깨워춰", "체력의소리05개획득"),
                ("나의길을인도해", "랜덤소리5개획득")], "나의길을인도해"),
            ("당신은운명의멜로디를어떻게들을건가요?", [
                ("계획을세웠어", "140으소모10개의행운의소리%5획득"), ("계획을세웠어", "1400소모10개의체력의소리%%획득"),
                ("마음가는대로해", "900소모10개의랜럼소리획득"), ("온세상이고요해", "300획득")], "온세상이고요해"),
            ("네운으로종은결과를얻고옆어?", [
                ("적극적으로행동해봐", "120으소모1개의랜럼잠재력획득"),
                ("신중하게행동하는게좋아", "100으소모1개의랜럼일반잠재력획득"), ("됐어", "300획득")], "신중하게행동하는게좋아"),
        ]
        for question, choices, expected in cases:
            self.check_choice(question, choices, expected)

    def check_choice(self, question, choices, expected):
        with self.subTest(question=question, choices=choices):
            # 正确项均不在首位，未命中任何规则时的默认选择必须使测试失败。
            self.assertNotEqual(choices[0][0], expected)
            node = "星塔_节点_进行对话选择_agent"
            context = Mock()
            context.get_node_data.return_value = {"attach": {"rules": self.rules, "lang_type": "kr"}}
            rows = [Choice(text, consequence, [i, 0, 1, 1]) for i, (text, consequence) in enumerate(choices)]
            event = EventRecognition()
            with patch.object(event, "_get_question_text", return_value=question), \
                    patch.object(event, "_get_choice_texts", return_value=rows):
                result = event.analyze(context, SimpleNamespace(node_name=node, image=None))
            selected = rows[result.box[0]]
            self.assertEqual(selected.text, expected)
            context.override_pipeline.assert_called_once_with({node: {"attach": {
                "last_question": question, "last_choice": expected, "last_consequence": selected.consequence,
            }}})


if __name__ == "__main__":
    unittest.main()
