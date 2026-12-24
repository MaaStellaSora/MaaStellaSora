"""Contract regressions for the shipped compact Actor and Maa's input seam."""
from dataclasses import replace
from pathlib import Path
from fractions import Fraction
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.critic.vendor import stella_sim as sim
from custom.climb_tower_neural.critic.presets import DeploymentPreset
from custom.climb_tower_neural.joint import inputs, note_belief, note_kernel, note_rules
from custom.climb_tower_neural.note_catalog import note_ids
from custom.climb_tower_neural.note_inventory import InitialNoteInventory
from custom.climb_tower_neural.shop_ui.context import Item


# Public event menu captured from the seeded Actor world.
POOLS = ((6, 0, 0), (6, 6, 0, 0, 0, 0, 0, 0, 0),
         (6, 6, 0), (6, 6, 6, 6, 0, 0, 0, 0, 0),
         (6, 6, 0), (6, 6, 6, 0, 0, 0, 0, 0, 0))
INITIAL = (2, 3, 0, 0, 7, 0, 7, 0, 0, 23, 0, 0, 0)
OPENING = (3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0)
EVENT_ACTIONS = (
    sim.Action("EVENT_OPTION", 10501, type=105),
    sim.Action("EVENT_OPTION", 10502, type=105),
    sim.Action("EVENT_OPTION", 10503, type=105),
    sim.Action("SKIP_EVENT", type=105),
)


def public_sample():
    core = replace(sim.PublicState(pools=POOLS, cap=sum(map(sum, POOLS))), phase="EVENT", node=4, floor=1,
        coins=480, cBel=((0, 1, Fraction(1)),), seen=(105,), eventId=105,
        eventOptions=(10501, 10502, 10503, 0))
    discs = (214046, 214059, 214009)
    notes = tuple(a + b for a, b in zip(INITIAL, OPENING))
    setup = note_rules.NoteSetup(tower="水风", main_disc_ids=discs)
    return inputs.JointRoot(core, notes, setup)


class JointHistoryOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = public_sample()
        cls.ids = note_ids()
        cls.by_id = {note: melody for melody, note in cls.ids.items()}

    def counts(self, values):
        return {self.by_id[90011 + i]: value for i, value in enumerate(values)}

    def replay(self, rows):
        from custom.climb_tower_neural.note_interval import NoteEffect, NoteEventChoice
        from custom.climb_tower_neural.joint.history import JointHistory
        from custom.climb_tower_neural.note_ledger import NoteLedger
        history = JointHistory(self.ids)
        initial = INITIAL
        ledger = NoteLedger()
        ledger.begin_run(dict(counts=self.counts(initial), complete=True), "光土")
        ledger.begin_battle("opening", floor=1, opening_included=True)
        ledger.observe(dict(counts=self.counts(self.public.notes)))
        history.append(ledger.finish_pending())
        for index, row in enumerate(rows):
            self.assertEqual(ledger.inventory.snapshot["counts"], row["before"])
            sources = row.get("mixed_sources") or [dict(row)]
            for item, source in enumerate(sources):
                metadata = {key: value for key, value in source.items() if key not in {"source_type", "before", "after"}}
                operation_id = f"following-{index}-{item}"
                if source["source_type"] == "event":
                    selection = NoteEventChoice(effect=NoteEffect.from_rule(
                        dict(dict(melody=None, probability=[1, 1]), **metadata.pop("note_effect"))))
                    ledger.begin_event(operation_id, selection, **metadata)
                    ledger.confirm_event_choice(event_id=operation_id)
                else:
                    ledger.begin_battle(operation_id, **metadata)
            ledger.observe(dict(counts=row["after"]))
            history.append(ledger.finish_pending())
        return history.belief(self.public.setup, initial, 3)

    def assert_same_posterior(self, actual, expected):
        self.assertEqual(actual.completed_battles, expected.completed_battles)
        actual = {branch.latent: branch.weight for branch in actual.branches}
        expected = {branch.latent: branch.weight for branch in expected.branches}
        self.assertEqual(actual.keys(), expected.keys())
        np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()),
                                   rtol=1e-12, atol=0)

    def test_mixed_battle_and_payment_respect_order_and_likelihood(self):
        before = self.public.notes
        dropped = tuple(value + (9 if i == 2 else 0) for i, value in enumerate(before))
        after = tuple(value - (5 if i == 2 else 0) for i, value in enumerate(dropped))
        battle = dict(source_type="battle", floor=3)
        payment = dict(source_type="event", floor=3,
            note_effect=dict(operation="spend", selection="random", count=5))
        expected, expected_mass = self.replay([
            dict(battle, before=self.counts(before), after=self.counts(dropped)),
            dict(payment, before=self.counts(dropped), after=self.counts(after))])
        actual, mass = self.replay([dict(source_type="combined_interval",
            before=self.counts(before), after=self.counts(after), mixed_sources=[battle, payment])])
        self.assertIsNotNone(actual)
        self.assertGreater(mass, 0)
        self.assert_same_posterior(actual, expected)
        np.testing.assert_allclose(mass, expected_mass, rtol=1e-12, atol=0)
        # The same net change is impossible when the empty type is spent first.
        reversed_belief, reversed_mass = self.replay([dict(source_type="combined_interval",
            before=self.counts(before), after=self.counts(after), mixed_sources=[payment, battle])])
        self.assertIsNone(reversed_belief)
        self.assertEqual(reversed_mass, 0)

        # The recorded pay-then-battle interval from seed 331 does admit a path.
        after_payment = (5, 2, 0, 0, 6, 0, 8, 0, 0, 34, 0, 0, 0)
        paid_first, mass = self.replay([dict(source_type="combined_interval",
            before=self.counts(before), after=self.counts(after_payment), mixed_sources=[payment, battle])])
        self.assertGreater(mass, 0)
        self.assertTrue(any(b.latent.type_counts_B == (1, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0)
                            for b in paid_first.branches))


class JointActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preset = DeploymentPreset("Maa full slots", POOLS)
        cls.public = public_sample()

    def test_unmapped_disc_uses_visible_needs_without_shifting_other_discs(self):
        from types import SimpleNamespace
        from custom.climb_tower_neural.joint.runtime import JointRuntime
        from custom.climb_tower_neural.note_catalog import load_rules
        from custom.climb_tower_neural.note_setup_reader import _bind_bag_concertos
        rules = note_rules.load_rules()
        levels = load_rules()["concerto_groups"]
        opening = InitialNoteInventory("水风", dict.fromkeys(note_ids(), 0), True)
        runtime = SimpleNamespace(notes=SimpleNamespace(inventory=SimpleNamespace(initial_inventory=lambda: opening)),
                                  require_tracker=lambda: SimpleNamespace(preset_data={"party": []}))
        joint = JointRuntime(runtime)
        for ids, unknown in ((self.public.setup.main_disc_ids, {1}), ((213001, 214001, 213002), {1, 3})):
            discs, cards = [], []
            for slot, disc in enumerate(ids, 1):
                groups = rules.discs[disc]["secondary_group_ids"]
                discs.append(dict(slot=slot, id=None if slot in unknown else disc,
                                  secondary_group_ids=[] if slot in unknown else groups))
                for group in groups:
                    level = 1 if cards else 2
                    cards.append(dict(slot=len(cards) + 1, group_id=None, requirements_complete=True,
                                      displayed_need_level=level, displayed_need=levels[str(group)][level - 1]["need"]))
            _bind_bag_concertos(discs, cards)
            runtime.notes.setup = dict(main_discs=discs, concertos=cards)
            observed, _initial = joint._setup()
            sample = replace(self.public.setup, main_disc_ids=ids)
            self.assertIsNone(observed.main_disc_ids[0])
            self.assertEqual(note_kernel.pools_for(observed), note_kernel.pools_for(sample))
            for actual, expected in zip(rules.concerto_requirements(observed), rules.concerto_requirements(sample)):
                np.testing.assert_array_equal(actual, expected)
            cards[0]["requirements_complete"] = False
            expected = rules.concerto_requirements(sample)[2]
            expected[0] = False
            np.testing.assert_array_equal(rules.concerto_requirements(joint._setup()[0])[2], expected)

    def test_concerto_scalar_and_batch_use_only_actual_catalogue_levels(self):
        from types import SimpleNamespace
        rules = note_rules.NoteRules(discs={1: {"secondary_group_ids": (7,)}},
            secondary_by_group={7: (
                {"id": 701, "level": 1, "score": 3, "need": {90011: 2}},
                {"id": 703, "level": 3, "score": 9, "need": {}},
            )})
        # A real empty requirement passes; missing levels 2, 4 and 5 do not.
        setup = note_rules.NoteSetup(tower="光土", main_disc_ids=(1, 1, 1))
        needs, levels, _present = rules.concerto_requirements(setup)
        notes = np.zeros((1, 13), dtype=np.int64)
        state = SimpleNamespace(notes=notes, concertos=needs[None], concerto_levels=levels[None])
        raw = np.zeros((1, 8), dtype=np.int64)
        raw[0, 6] = 2
        self.assertEqual(rules.concerto_levels(notes[0], setup).tolist(), [3, 3, 3])
        self.assertEqual(inputs._concerto_change(state, raw).tolist(), [[0]])
        # Removing the real empty row exposes the exact deterministic gain.
        rules = replace(rules, secondary_by_group={7: rules.secondary_by_group[7][:1]})
        needs, levels, _present = rules.concerto_requirements(setup)
        state.concertos, state.concerto_levels = needs[None], levels[None]
        self.assertEqual(inputs._concerto_change(state, raw).tolist(), [[3]])
        self.assertEqual(notes.sum(), 0)

    def test_compact_actor_scores_new_catalogue_disc_at_each_multiplier(self):
        from unittest.mock import patch
        from tower_temp_directory import TowerTempDirectory
        from custom.climb_tower_neural import note_catalog
        from custom.climb_tower_neural.maa_hook import ValueModelRuntime

        # An additional ID with the same concerto requirements must score like the reference disc.
        catalog = note_catalog.load_rules()
        original, *others = self.public.setup.main_disc_ids
        disc = next(row for row in catalog["discs"] if row["id"] == original)
        new_id = max(row["id"] for row in catalog["discs"]) + 1
        self.enterContext(patch.dict(catalog, discs=[*catalog["discs"], dict(disc, id=new_id)]))
        clear_rules = note_rules.load_rules.cache_clear
        clear_rules()
        self.addCleanup(clear_rules)
        setup = replace(self.public.setup, main_disc_ids=(new_id, *others))
        belief = note_belief.PublicNoteBelief.initial(note_kernel.pools_for(setup))
        belief, _likelihood = belief.condition("opening_battle", OPENING, 1)

        runtime = ValueModelRuntime(self.enterContext(TowerTempDirectory()))
        self.assertTrue(runtime.select_model({}))
        model = runtime.model
        self.assertTrue(runtime.select_model({"concerto_weight": ""}))
        self.assertEqual(model.concerto_weight, 0)
        public = replace(self.public, setup=setup)
        scores = []
        for weight in (0., .1, 2., 10.):
            with self.subTest(weight=weight):
                self.assertTrue(runtime.select_model({"concerto_weight": str(weight)}))
                self.assertIs(runtime.model, model)
                actions = EVENT_ACTIONS[:-1]
                with patch.object(runtime.joint, "prepare_scoring", return_value=((public, belief, 1),)) as prepare:
                    decision = model.decide(public.core, actions, self.preset)
                prepare.assert_called_once_with(public.core, None, shop_menu=None)
                values = decision.values
                self.assertEqual(tuple(row.action for row in values), actions)
                policy = [row.predicted_value for row in values]
                self.assertTrue(np.isfinite(policy).all())
                self.assertEqual(decision.selected, values[np.argmax(policy)])
                scores.append(policy)
                if weight == 0.:
                    np.testing.assert_allclose(policy, [70.473549, 71.355400, 70.385231], rtol=0, atol=1e-4)
                if weight == 2.:
                    # Independent CPU FP32 forward pass on the same ordered input and menu.
                    reference = [
                        [66.586250, 67.384918, 66.429184],
                        [9.308657, 9.344786, 9.339175],
                        [85.203564, 86.074490, 85.107534],
                    ]
                    actual = [[row.ordinary_return for row in values],
                              [row.concerto_return for row in values], policy]
                    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-4)
        self.assertNotEqual(scores[0], scores[-1])

    def test_final_shop_scores_whole_orders_and_logs_only_the_chosen_basket(self):
        from unittest.mock import Mock
        from utils.logger import translate
        from custom.climb_tower_neural.decision_log import log_forecast
        from custom.climb_tower_neural.joint.shelf import ShopGood, purchase_action
        from custom.climb_tower_neural.value_model import ValueModel
        setup = note_rules.NoteSetup("水风", (None,) * 3, observed_concertos=(
            note_rules.ObservedConcerto(0, (90011,), (5, 10)),))
        state = sim.PublicState(pools=POOLS, cap=84, phase="SHOP", floor=20, node=len(sim.ROUTE) + 1,
                                shopOrdinal=4, shopReturnPhase="END", restocks=0, coins=180)
        goods = tuple(ShopGood(i, "note", 90011, 5, 90, 90) for i in range(2))
        root = inputs.JointRoot(state, (0,) * 13, setup, goods)
        notes = tuple(purchase_action(g.sid, g.price, note_id=g.note_id) for g in goods)
        actions = (*notes, sim.Action("LEAVE"))
        joint = Mock()
        joint.prepare_scoring.return_value = ((root, None, 1.),)
        model = ValueModel(joint=joint)
        zero = model.decide(state, actions, self.preset)
        self.assertEqual([row.purchases for row in zero.values], [()])
        model.concerto_weight = 1.5
        order = model.decide(state, actions, self.preset)
        self.assertEqual([row.predicted_value for row in order.values], [0, 1.5, 3])
        self.assertEqual(order.selected.purchases, notes)
        self.assertEqual(order.expected_final_levels, (6, 2))
        logger = Mock()
        restock = sim.Action("RESTOCK", price=90)
        variants = tuple(replace(row, action=restock) for row in order.values[:2])
        labels = dict(zip((*actions, restock), ("A", "B", "Leave", "Restock")))
        summary = translate("$agent.custom.action.climb_tower_neural.action_buy_notes_then", action="Restock")
        log_forecast(logger, replace(order, values=(*order.values, *variants)), 6, labels)
        text = logger.info.call_args.args[1]["options"]
        self.assertEqual(text.count(r"\u000a"), 2)
        self.assertIn("→ +3.00 A + B + Leave", text)
        self.assertIn(f"+1.50 {summary}", text)
        direct = replace(variants[0], predicted_value=4, expected_total=10)
        log_forecast(logger, replace(order, selected=direct, values=(*order.values, direct, variants[1])), 6, labels)
        text = logger.info.call_args.args[1]["options"]
        self.assertIn("→ +4.00 Restock", text)
        self.assertIn(translate("$agent.custom.action.climb_tower_neural.action_buy_notes_then", action="Leave"), text)
        self.assertNotIn("A +", text)

    def test_last_read_inventory_is_carried_only_for_scoring_and_new_reads_replace_it(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from custom.climb_tower_neural.joint.runtime import JointRuntime
        from custom.climb_tower_neural.joint.shelf import prepare_shop
        from custom.climb_tower_neural.note_ledger import NoteLedger
        from custom.climb_tower_neural.note_runtime import NoteRuntime
        from custom.climb_tower_neural.session import RunSession
        from custom.climb_tower_neural.value_model import ValueModel
        sample = public_sample()
        by_id = {note: melody for melody, note in note_ids().items()}
        counts = lambda values: {by_id[90011 + i]: value for i, value in enumerate(values)}
        tracker = SimpleNamespace(preset=self.preset, preset_data={"party": []})
        runtime = SimpleNamespace(collector=SimpleNamespace(enabled=False),
            session=RunSession(), require_tracker=lambda: tracker, logger=Mock())
        runtime.notes = notes = NoteRuntime(runtime)
        notes.ledger = NoteLedger()
        initial = counts(INITIAL)
        notes.ledger.begin_run(dict(counts=initial, complete=True), sample.setup.tower)
        notes.setup = {"main_discs": [dict(slot=i, id=disc)
                                     for i, disc in enumerate(sample.setup.main_disc_ids, 1)]}
        joint = runtime.joint = JointRuntime(runtime)
        tracker.preset_data["party"] = [dict(role=1, character_id=next(iter(joint.elements)))]
        notes.ledger.begin_battle("opening", floor=1, opening_included=True)
        notes.ledger.observe(dict(counts=counts(sample.notes)))
        notes.finish("opening_reward")

        def observe(values):
            observation = dict(counts=counts(values), complete=None not in values,
                missing=[by_id[90011 + i] for i, value in enumerate(values) if value is None],
                scope_melodies=list(by_id.values()), conflicts=[], readings=[], bar_present=True)
            notes.publish_hud_inventory(observation, "event")

        observe(sample.notes)
        observe((None, *sample.notes[1:]))

        roots = joint.prepare_scoring(sample.core, None)
        self.assertEqual(roots[0][0].notes, sample.notes)
        self.assertEqual(roots[0][0].shelf_generation, 0)
        self.assertIsNone(notes.inventory_counts()[by_id[90011]])
        model = ValueModel(joint=joint)
        model.concerto_weight = 2
        actions = EVENT_ACTIONS[:-1]
        carried = model.decide(sample.core, actions, self.preset)
        self.assertEqual(carried.concerto_weight, 2)

        # A carried forecast must not make the unread physical note good buyable.
        runtime.session.observe_shelf([Item(grid_num=1, internal_name=by_id[90011], quantity=5, price=90)],
                                      shop_visit_id="later")
        shelf = runtime.session.shelf_snapshot()
        menu = prepare_shop(sample.core,
            [sim.Action("BUY", index=1, price=90), sim.Action("LEAVE")], shelf, notes.purchase_inventory(),
            enhancement_cost=0)
        self.assertEqual([action.kind for action in menu.actions], ["LEAVE"])
        reward = replace(sample.core, phase="PAGE", source=sim.Source("regular", "any", 0, "SHOP"))
        roots = joint.prepare_scoring(reward, None)
        self.assertEqual(roots[0][0].full_stock, menu.goods)

        updated = (sample.notes[0] + 1, *sample.notes[1:])
        observe(updated)
        roots = joint.prepare_scoring(sample.core, None)
        self.assertEqual(roots[0][0].notes, updated)
        recovered = model.decide(sample.core, actions, self.preset)
        self.assertEqual(recovered.concerto_weight, 2)
        # No historical reading for this count means there is nothing to carry.
        notes.ledger.inventory.last_displayed_counts[by_id[90011]] = None
        observe((None, *sample.notes[1:]))
        roots = joint.prepare_scoring(sample.core, None)
        packet = inputs.prepare_inputs(roots, actions, self.preset, 2)
        self.assertEqual((~packet["joint_state"].note_known).sum(), 1)
        for weight in (2, 0):
            model.concerto_weight = weight
            decision = model.decide(sample.core, actions, self.preset)
            self.assertIn("note_inventory_incomplete", decision.input_issues)
            self.assertEqual(decision.concerto_weight, weight)
            self.assertTrue(np.isfinite(decision.expected_final_levels).all())


if __name__ == "__main__":
    unittest.main()
