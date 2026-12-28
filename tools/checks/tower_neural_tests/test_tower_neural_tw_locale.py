"""Taiwan-server catalogues and text consumed by the shared tower flow."""
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))

from custom.climb_tower.climb_tower_shop.context import ShopContext
from custom.climb_tower_neural.event_mapping import TEXT, match_event
from custom.climb_tower_neural.event_rules import QUIZZES, RULES
from custom.climb_tower_neural.language import SUPPORTED_LANGUAGES, catalog_name_field
from custom.climb_tower_neural.note_catalog import load_rules
from custom.climb_tower_neural.note_setup_reader import resolve_disc_name


DATA = ROOT / "agent/custom/climb_tower_neural/data"
PIPELINE = ROOT / "assets/resource"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TaiwanTowerLocaleTests(unittest.TestCase):
    def test_region_uses_taiwan_catalogue_names(self):
        self.assertIn("tw", SUPPORTED_LANGUAGES)
        self.assertEqual(catalog_name_field("tw"), "name_zh_tw")

    def test_every_catalog_row_has_a_taiwan_name(self):
        potentials = load(DATA / "potential_name_catalog.json")["potentials"]
        characters = load(DATA / "character_name_catalog.json")["characters"]
        unnamed = [row["potential_id"] for row in potentials if not row.get("name_zh_tw")]
        self.assertEqual(unnamed, [514414, 514415])
        self.assertNotIn("!NONEED!", {row.get("name_zh_tw") for row in potentials})
        self.assertTrue(all(row.get("name_zh_tw") for row in characters))

    def test_event_text_covers_the_shared_menus(self):
        cn, tw = TEXT["cn"], TEXT["tw"]
        self.assertEqual(set(tw["questions"]), set(cn["questions"]))
        self.assertEqual(set(tw["options"]), set(cn["options"]))
        for option, row in tw["options"].items():
            self.assertEqual(len(row["labels"]), len(cn["options"][option]["labels"]), option)
            self.assertTrue(row["consequence"], option)
        self.assertTrue(all(len(rows) == 4 for rows in tw["questions"].values()))
        differ = sum(tw["questions"][key][0] != cn["questions"][key][0] for key in tw["questions"])
        self.assertGreater(differ, len(tw["questions"]) // 2)

    def test_taiwan_menu_text_resolves_the_visible_events(self):
        tested = 0
        for event, ids in RULES["menus"].items():
            if len(ids) < 2 or str(event) not in TEXT["tw"]["questions"]:
                continue
            choices = [SimpleNamespace(text=TEXT["tw"]["options"][str(option)]["labels"][0],
                                       consequence=TEXT["tw"]["options"][str(option)]["consequence"])
                       for option in ids]
            matched = match_event(choices, question=TEXT["tw"]["questions"][str(event)][0], language="tw")
            correct = QUIZZES[event]["correct_option_id"] if event in QUIZZES else None
            expected = ((int(event), {ids.index(correct): correct}) if correct is not None
                        else (int(event), dict(enumerate(ids))))
            self.assertEqual(matched, expected, event)
            tested += 1
        self.assertGreater(tested, 0)

    def test_taiwan_disc_names_resolve_to_their_ids(self):
        discs = load_rules()["discs"]
        self.assertEqual(sum(1 for disc in discs if disc.get("name_zh_tw")), len(discs))
        for disc in discs:
            resolved, _, _ = resolve_disc_name(disc["name_zh_tw"])
            self.assertIsNotNone(resolved, disc["id"])
            self.assertEqual(resolved["id"], disc["id"])

    def test_taiwan_shop_catalogue_accepts_the_simplified_pummel_read(self):
        translations = load(ROOT / "agent/custom/climb_tower/climb_tower_shop/item_translations.json")
        shop = ShopContext(SimpleNamespace(lang="tw", item_translations=translations, item_rois=[]))
        self.assertEqual(shop.parse_item_name("强攻之音"), "melody_of_pummel")
        self.assertEqual(shop.parse_item_name("強攻之音"), "melody_of_pummel")

    def test_taiwan_bag_skill_tab_reads_the_client_label(self):
        overrides = load(PIPELINE / "tw/pipeline/climb_tower/climb_tower_agent_sub_bag.json")
        expected = overrides["星塔_背包_打开秘纹技能_agent"]["recognition"]["param"]["expected"]
        self.assertTrue(any(re.search(pattern, "祕紋技能") for pattern in expected))

    def test_taiwan_overrides_only_declare_existing_base_nodes(self):
        for path in sorted((PIPELINE / "tw/pipeline/climb_tower").glob("climb_tower_neural*.json")):
            base = load(PIPELINE / "base/pipeline/climb_tower" / path.name)
            overrides = load(path)
            self.assertLessEqual(set(overrides), set(base), path.name)
            for node in overrides.values():
                self.assertTrue(node.get("attach") or node["recognition"]["param"]["expected"], path.name)
