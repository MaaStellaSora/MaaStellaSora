"""新版爬塔韩服 OCR 处理的回归测试。除注明的以外，输入字符串均来自韩服实机日志中的 OCR 结果。"""

import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
KR_PIPELINE = ROOT / "assets/resource/kr/pipeline/climb_tower"

# 单测不启动原生 AgentServer 的消息线程；动作逻辑仍使用真实 Python 绑定类型。
with patch("maa.agent.agent_server.AgentServer.custom_action", side_effect=lambda _name: lambda cls: cls), \
        patch("maa.agent.agent_server.AgentServer.custom_recognition", side_effect=lambda _name: lambda cls: cls):
    from custom.climb_tower.climb_tower_shop import context as shop_context
    from custom.climb_tower.climb_tower_shop.handler import ShopHandler
    from custom.climb_tower.climb_tower_potential.interactor import PotentialInteractor


def kr_replace(file_name, node):
    """按 kr pipeline 中节点的 replace 规则处理文字。"""
    data = json.loads((KR_PIPELINE / file_name).read_text(encoding="utf-8"))
    replace = data[node]["recognition"]["param"]["replace"]

    def apply(text):
        for pattern, value in replace:
            text = re.sub(pattern, value, text)
        return text
    return apply


class KoreanPotentialLevelTests(unittest.TestCase):
    parse = staticmethod(PotentialInteractor._parse_korean_level_text)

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
        ]:
            with self.subTest(text=text, width=width):
                self.assertEqual(self.parse(text, width), expected)

    def test_other_servers_use_original_parser(self):
        interactor = PotentialInteractor.__new__(PotentialInteractor)
        results = [SimpleNamespace(text="4", box=[0, 0, 10, 10]), SimpleNamespace(text="5", box=[20, 0, 10, 10])]
        with patch.object(PotentialInteractor, "_recognize", return_value=results):
            self.assertEqual(interactor.get_potential_level([0, 0, 1, 1]), (4, 5))


class KoreanShopTests(unittest.TestCase):
    def handler(self):
        with patch.object(shop_context, "Melodies"):
            data = shop_context.ShopContext(params=SimpleNamespace(lang="kr", item_translations=shop_context.ITEM_TRANSLATIONS))
        handler = ShopHandler.__new__(ShopHandler)
        handler.data = data
        return handler

    def test_item_name_and_quantity(self):
        # 「체력의소리초15」来自实机日志（「×」被识别成「초」），其余按游戏文本的格式构造
        handler = self.handler()
        for text, expected in [
            ("체력의소리초15", ("melody_of_stamina", 15)),
            ("물의 소리×5", ("melody_of_aqua", 5)),
            ("집품의소리x15", ("melody_of_focus", 15)),
            ("잠재력 특제 음료", ("potential_drink", 1)),
            ("잠재력특제음료", ("potential_drink", 1)),
        ]:
            with self.subTest(text=text):
                self.assertEqual(handler._parse_item_name(text), expected)

    def test_price(self):
        # 韩服 OCR 会把价格前的金币图标识别成「0」，并把原价和折扣价连在一起（「0200100」= 原价 200、折扣价 100）
        price = kr_replace("climb_tower_agent_sub_shop.json", "星塔_节点_商店_购物_识别物品价格_agent")
        for raw, expected in [
            ("0200", 200), ("0200160", 160), ("0200100", 100), ("0400'", 400), ('"040o"', 400),
            ('090"', 90), ('6%072"', 72), ('09072"', 72), ('O9072"', 72), ('09045"', 45), ("04%0320", 320),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(ShopHandler._clean_and_extract_price([price(raw)]), expected)

    def test_enhancement_cost_ignores_icon(self):
        # 强化按钮左侧的图标会被识别成「2」
        cost = kr_replace("climb_tower_agent_sub_shop.json", "星塔_节点_商店_识别强化所需金币_agent")
        for raw, expected in [
            ("2강화무료이", "0"), ("2강화[무료이", "0"), ("강화[무료이", "0"),
            ("2강화[60이", "60"), ("2강화[120이", "120"), ("2강화[180이", "180"), ("강화180이", "180"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(cost(raw), expected)


class KoreanEventRuleTests(unittest.TestCase):
    rules = json.loads((ROOT / "agent/agent_config/ascension_event_kr.json").read_text(encoding="utf-8"))

    def choose(self, question, choices):
        """与 climb_tower_event/main.py 相同：按规则顺序，选第一个选项和后果都匹配的选项。"""
        def match(text, patterns):
            return not patterns or any(re.search(p, text, re.IGNORECASE) for p in patterns)
        for rule in self.rules:
            if not match(question, rule.get("question")):
                continue
            hits = [c for c in choices if match(c[0], rule.get("choices")) and match(c[1], rule.get("consequences"))]
            if hits:
                return hits[0][0]
        return None

    def test_logged_events(self):
        cases = [
            ("욕망에충실하다는건어떤걸말하는것같아?", [
                ("현재를줄기자]", "정답을선택하면랜덤소리10개를획득합니다]"),
                ("과식은금물!", "정답을선택하면랜덤소리10개를획득합니다]"),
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
                ("신중하게행동하는게좋아", "100으소모1개의랜럼일반잠재력획득"),
                ("적극적으로행동해봐", "120으소모1개의랜럼잠재력획득"), ("됐어", "300획득")], "신중하게행동하는게좋아"),
        ]
        for question, choices, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(self.choose(question, choices), expected)

    def test_rules_match_cn_rules(self):
        cn = json.loads((ROOT / "agent/agent_config/ascension_event_cn.json").read_text(encoding="utf-8"))
        self.assertEqual([r["description"] for r in self.rules], [r["description"] for r in cn])


if __name__ == "__main__":
    unittest.main()
