"""Resolve bag and reward titles, including inferred identities."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural import bag_preset_reader, bag_preset_scan, preset_tool
from custom.climb_tower_neural.bag_preset_card import BagCard
from custom.climb_tower_neural.observation import PotentialObservationIncomplete
from custom.climb_tower_neural.potential_catalogue import PotentialNameIndex
from custom.climb_tower_neural.potential_identity import bind_offer_cards, resolve_card_bindings
from tower_preset_fixture import deployment_preset


def card(name, target, old=0):
    return SimpleNamespace(name=name, rarity="common", core=False, old_level=old,
                           recommended=True, recommended_level=target, selected=False,
                           layout=SimpleNamespace(trekker_roi=[0, 0, 40, 40]))


class ProvisionalIdentityTests(unittest.TestCase):
    def test_one_missing_title_needs_distinct_exact_peers_of_its_own_quality(self):
        rows = [dict(name_zh_cn=name, item_stype=41, item_rarity=2)
                for name in ("飚速手推车", "第二张", "第三张")]
        missing = dict(rarity_class="common", name_confirmed=False)
        peers = [dict(name=name, rarity_class="common", name_confirmed=True)
                 for name in ("第二张", "速手推车")]
        cards = [missing, *peers, dict(rarity_class="rare")]
        self.assertIs(preset_tool._remaining_card(missing, cards, rows, "name_zh_cn"), rows[2])
        for text in ("第二张", "第二", "无关名称"):
            peers[1]["name"] = text
            self.assertIsNone(preset_tool._remaining_card(missing, cards, rows, "name_zh_cn"))

    def test_late_scroll_motion_is_applied_once_and_stillness_is_not_the_bottom(self):
        import numpy as np

        reader = bag_preset_reader.BagPresetReader(Mock(), "cn", {})
        strip = np.random.default_rng(3).integers(0, 256, (900, 1280, 3), dtype=np.uint8)
        strip[:, 947:954] = 0
        reader.remember_view(strip[:720])
        self.assertEqual(reader.apply_scroll(strip[165:885]), -165)
        with patch.object(reader, "confirm_display", return_value=True), patch.object(reader, "_feed", return_value=[]) as feed:
            self.assertFalse(reader.read_page(strip[169:889]))
            self.assertTrue(reader.read_page(strip[169:889]))
            self.assertEqual(reader._offset, 169)
            feed.assert_called_once()
        self.assertFalse(reader.at_bottom())
        self.assertFalse(reader.party_complete())
        bottom = strip[165:885].copy()
        bottom[510:684, 947:954] = (195, 175, 15)
        self.assertEqual(reader.apply_scroll(bottom), 4)
        self.assertTrue(reader.at_bottom())
        self.assertEqual(reader._offset, 165)
        with self.assertRaisesRegex(ValueError, "0名角色"):
            reader.result()

    def test_known_bag_reads_all_missing_titles_before_scrolling(self):
        import numpy as np

        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        normalized = np.zeros((720, 1280, 3), dtype=np.uint8)
        normalized[500:684, 947:954] = (195, 175, 15)
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False),
            clear_hit_count=Mock(), get_node_data=lambda node: dict(action=dict(param=dict(
                begin=[926, 625, 1, 1], end=[[926, 385, 1, 1]], duration=[600], end_hold=[1000], contact=0))))
        reader = bag_preset_reader.BagPresetReader(context, "cn", {"potentials": []})
        slots = (7, 8, 9, 11, 12, 13, 14, 15)
        cards = [BagCard("common", i - 1, levels={0}, targets={0}, rarities={"common"})
                 for i in range(1, 17)]
        cards[0].name_evidence = {"text": "替代卡"}
        cards[slots[1] - 1].readings.append(dict(text="旧卡", source="page", score=.85))
        reader._members = [dict(position=87, name="已知角色", cards=cards)]
        reader._missing = [bag_preset_reader._CardIssue(87, i, "name") for i in slots]
        reading = SimpleNamespace(title="旧卡", selected=True, shift=0)

        def shift(*_):
            if reading.shift is None:
                raise ValueError("列表位置未确认")
            return reading.shift

        def run(context, entry, observers, **kwargs):
            prefix = "星塔_神经网络_背包预设_"
            for node in (bag_preset_scan.SCROLL_TOP_NODE, bag_preset_scan.SCROLL_NODE):
                self.assertEqual(kwargs["overrides"][node], {"action": {"param": {
                    "begin": [1389, 938, 1, 1], "end": [[1389, 578, 1, 1]],
                }}})

            def observe(node, title, *, selected=True, shift=0):
                reading.title, reading.selected, reading.shift = title, selected, shift
                return observers[prefix + node](context, image)

            def confirm(node, title, invalid_title):
                for bad_title, invalid in ((invalid_title, {}), (title, {"selected": False}),
                                           (title, {"shift": 3}), (title, {"shift": None})):
                    self.assertIsNone(observe(node, title))
                    self.assertIsNone(observe(node, bad_title, **invalid))
                self.assertIsNone(observe(node, title))
                self.assertIsNotNone(observe(node, title))

            for slot in slots:
                self.assertIsNotNone(observe("详情目标", "旧卡"))
                if slot == slots[0]:
                    self.assertIsNone(observe("详情名称", "旧卡"))
                    self.assertIsNotNone(observe("另选卡片", "旧卡"))
                    confirm("返回目标卡", "替代卡", "旧卡")
                title = "旧卡" if slot == slots[1] else f"卡片{slot}"
                confirm("详情名称", title, "")
            return SimpleNamespace(status=SimpleNamespace(succeeded=True))

        with patch.object(bag_preset_scan.Interactor, "run_observed_task", side_effect=run), \
                patch.object(bag_preset_scan.Interactor, "capture", return_value=image), \
                patch.object(bag_preset_reader, "resize_cubic", return_value=normalized), \
                patch.object(reader, "_known_member", return_value=True), \
                patch.object(reader, "result") as result, \
                patch.object(bag_preset_scan, "selected_card", side_effect=lambda *_: reading.selected), \
                patch.object(bag_preset_reader, "content_shift", side_effect=shift), \
                patch.object(bag_preset_scan, "read_detail_title", side_effect=lambda *_: reading.title):
            self.assertIs(bag_preset_scan.read_preset_pages(reader), result.return_value)
        self.assertEqual([cards[i - 1].name_evidence["text"] for i in slots],
                         ["旧卡" if i == slots[1] else f"卡片{i}" for i in slots])

    def test_missing_title_uses_the_owner_before_forcing_a_close_match(self):
        rows = [dict(identity=i, potential_id=i, role=role, rarity_class="common", target_level=0, name_zh_cn=name)
                for i, (role, name) in enumerate(((2, "奇境跃壤"), (2, "刻度爆表"), (3, "锦上添花")), 1)]
        index = PotentialNameIndex(dict(language="cn", party=[], recognition_catalog=rows))
        tracker = SimpleNamespace(catalogue=index.catalogue, name_index=index, holdings=SimpleNamespace(levels=dict),
                                  provisional_items=index.provisional_items, trekkers={})
        screen = Mock()

        def resolve(*titles):
            return resolve_card_bindings(screen, tracker, [card(name, 0) for name in titles],
                                         0, single_role=True)[0]

        binding = resolve("奇境壤")
        self.assertTrue(binding.estimated)
        self.assertEqual(binding.item["identity_runtime_status"], "inferred")
        with self.assertRaises(PotentialObservationIncomplete):
            resolve("奇境")
        self.assertEqual(resolve("奇境", "刻度爆表").item["identity"], 1)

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
        state = ObservationTracker(deployment_preset(name="holding-correction", party=base.preset_data["party"]),
                                   Mock(), base.model)
        state.observe_route("CORE", 480)
        state._route = replace(state.route, state=replace(state.state, phase="ADVANCE"))

        def open_cards(readings, source):
            for index, reading in enumerate(readings):
                reading.index, reading.new_level = index, 2 if reading.old_level == 0 else 3
            bindings = resolve_card_bindings(Mock(), state, readings, 0, single_role=True)
            state.open_page(SimpleNamespace(params=SimpleNamespace(potential_source=source),
                current_coin=480, potentials=readings, resolved_items=tuple(b.item for b in bindings),
                core_potential=False, level_upped=False, refresh_count=0))
            return readings[0]

        first = open_cards([card("Unreadable", -1), card("Unreadable", -1), card("Unreadable", 0)], "default")
        state.selected(first)
        state.close_potential_page()
        state._route = replace(state.route, state=replace(state.state, phase="SHOP"))
        upgrade = open_cards([card("Unreadable", 6, 2)], "enhance")
        self.assertEqual(state.holdings.levels(), {(1, "local:4"): 2})
        self.assertEqual(sim.score(sim._select(state.state, 1)) - sim.score(state.state), 1)
        state.selected(upgrade)
        self.assertEqual(state.state.H, ((1, 2, 6, 3, 1),))
        self.assertIn("local:3", state.identity_pools.slots[1])

    def test_drink_offer_learns_bindings_only_after_stock_is_valid(self):
        import numpy as np

        from test_tower_neural_wallet_state import tracker_at_quiz
        from custom.climb_tower_neural.observation import ObservationTracker
        from custom.climb_tower_neural.shop_drink_purchase import DrinkPurchase
        from custom.climb_tower_neural.value_model import replace

        base = tracker_at_quiz()
        member = base.preset_data["party"][0]
        member["local_potential_catalogue"] = True
        for index, item in enumerate(member["targets"]):
            item.pop("potential_id")
            item.update(local_identity=f"local:{index}", provisional=True, bag_display_index=index,
                        name_ja_jp="oldbag")
        member["targets"][3]["target_level"] = 2
        tracker = ObservationTracker(deployment_preset(name="drink-rejection", party=base.preset_data["party"]), Mock(), base.model)
        tracker._route = replace(tracker.route, state=replace(tracker.state, phase="SHOP"))
        screen = Mock()
        screen.crop_screenshot.return_value = np.ones((1, 1))
        screen.match_trekker.return_value = False
        item = SimpleNamespace(price=100, trekker_specified=False, grid_num=1,
                               generation_id=tracker.session.shelf_generation_id)
        purchase = DrinkPurchase(tracker.session, item, "drink-operation", "drink")

        def read_offer(name):
            offered = card(name, 2)
            offered.index, offered.new_level = 0, 1
            bindings = bind_offer_cards(screen, tracker, [offered], 0, single_role=True)
            return SimpleNamespace(params=SimpleNamespace(potential_source="drink"), potentials=[offered],
                offer_bindings=bindings, resolved_items=tuple(binding.item for binding in bindings.cards),
                current_coin=310, core_potential=False, level_upped=False, refresh_count=0)

        offer = read_offer("xyz")
        self.assertFalse(offer.offer_bindings.cards[0].estimated)
        self.assertEqual(offer.potentials[0].trekker.index, 0)
        self.assertFalse(tracker.trekkers)
        original_pools = tracker.identity_pools.snapshot()
        with self.assertRaisesRegex(ValueError, "在售库存"):
            tracker.open_page(offer, drink=purchase)
        self.assertEqual(tracker.state.coins, 310)
        self.assertEqual(tracker.identity_pools.snapshot(), original_pools)
        self.assertFalse(tracker.trekkers)
        self.assertFalse(tracker.provisional_matcher.aliases)
        probe, = resolve_card_bindings(screen, tracker, [card("xyz", -1)], 0, single_role=True)
        self.assertTrue(probe.estimated)

        stock = ((2, 0, 0), (0, 0, 0))
        tracker._route = replace(tracker.route, state=replace(tracker.state, stock=stock))
        tracker.open_page(offer, drink=purchase)
        accepted, = resolve_card_bindings(screen, tracker, [card("xyz", -1)], 0, single_role=True)
        self.assertEqual(accepted.item["identity"], "local:3")
        self.assertFalse(accepted.estimated)
        self.assertTrue(tracker.trekkers[1].image.size)
        tracker.open_page(read_offer("uvw"), drink=purchase)
        self.assertEqual(tracker.state.stock, ((1, 0, 0), (0, 0, 0)))
        self.assertEqual(tracker.provisional_matcher.aliases[1, "local:3"], {"xyz", "uvw"})

    def test_anonymous_bag_count_keeps_other_copies_through_successive_takes(self):
        from test_tower_neural_wallet_state import tracker_at_quiz
        from custom.climb_tower_neural.observation import ObservationTracker
        from custom.climb_tower_neural.value_model import replace

        base = tracker_at_quiz()
        local = base.preset_data["party"][0]["targets"][6]
        local.pop("potential_id")
        local.update(local_identity="extra-copies", provisional=True)
        preset = deployment_preset(name="anonymous-count", party=base.preset_data["party"],
                      initial_inventory=[dict(local, role=1, level=1, count=2)])
        tracker = ObservationTracker(preset, Mock(), base.model)
        tracker.initialize_bag_inventory()
        tracker._route = replace(tracker.route, state=replace(tracker.state, phase="SHOP"))
        item = tracker.catalogue["extra-copies"]
        for before, after in ((1, 2), (2, 3)):
            offered = card("extra-copies", 0, old=before)
            offered.index, offered.new_level = 0, after
            page = SimpleNamespace(params=SimpleNamespace(potential_source="enhance"),
                current_coin=480, potentials=[offered], resolved_items=(item,),
                core_potential=False, level_upped=False, refresh_count=0)
            tracker.open_page(page)
            tracker.open_page(page)
            self.assertEqual(tracker.holdings.level((1, "extra-copies")), before)
            tracker.selected(offered)
            tracker.selected(offered)
            self.assertEqual(tracker.state.H, ((1, 2, 0, 1, 1), (1, 2, 0, after, 1)))
            tracker.close_potential_page()
