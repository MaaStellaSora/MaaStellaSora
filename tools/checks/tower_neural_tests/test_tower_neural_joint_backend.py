"""Contract regressions for the shipped one-network model and Maa's input seam."""
from dataclasses import replace
from pathlib import Path
from fractions import Fraction
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural.critic.vendor import stella_sim as sim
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
        history = JointHistory()
        initial = INITIAL
        ledger = NoteLedger()
        ledger.begin_run(dict(counts=self.counts(initial), complete=True), "光土")
        ledger.begin_battle("opening", floor=1, opening_included=True)
        ledger.observe(dict(counts=self.counts(self.public.notes)))
        history.append(ledger.finish_pending())
        history.belief(self.public.setup, initial, 1)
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
        posterior = history.belief(self.public.setup, initial, 3)
        # This replay contains a floor 3 battle. A cached result must respect a shorter route.
        self.assertEqual(history.belief(self.public.setup, initial, 1), (None, 0.0))
        return posterior

    def assert_same_posterior(self, actual, expected):
        self.assertEqual(actual.completed_battles, expected.completed_battles)
        actual = {branch.latent: branch.weight for branch in actual.branches}
        expected = {branch.latent: branch.weight for branch in expected.branches}
        self.assertEqual(actual.keys(), expected.keys())
        np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()),
                                   rtol=1e-12, atol=0)

    def test_surprise_state_needs_a_closed_route_even_when_stock_is_missing(self):
        from custom.climb_tower_neural.critic.rules import BATTLE_ROUTE
        from custom.climb_tower_neural.joint.history import JointHistory
        from custom.climb_tower_neural.note_ledger import NoteLedger

        history, without_opening = JointHistory(), JointHistory()
        ledger = NoteLedger()
        ledger.begin_run(dict(counts={}, complete=False), "水风")
        for floor in BATTLE_ROUTE:
            if floor == 18:
                self.assertFalse(history.surprise_exhausted(BATTLE_ROUTE))
            ledger.begin_battle(floor, floor=floor, opening_included=floor == 1)
            interval = ledger.finish_pending(final=True)
            history.append(interval)
            if floor != 1:
                without_opening.append(interval)
            if floor == 18:
                break
        self.assertTrue(history.surprise_exhausted(BATTLE_ROUTE))
        self.assertFalse(without_opening.surprise_exhausted(BATTLE_ROUTE))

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
        self.assertEqual(paid_first.completed_battles, (1, 3))
        self.assertTrue(any(b.latent.surprise_used == 1 for b in paid_first.branches))


class JointActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
            expected = rules.concerto_layout(sample)
            np.testing.assert_array_equal(rules.concerto_layout(observed), expected)
            cards[0]["requirements_complete"] = False
            expected[0] = 0
            np.testing.assert_array_equal(rules.concerto_layout(joint._setup()[0]), expected)

    def test_surplus_notes_are_worth_buying_for_exchange(self):
        from custom.climb_tower_neural.joint.orders import action_plans
        from custom.climb_tower_neural.joint.shelf import ShopGood, purchase_action
        setup = note_rules.NoteSetup("水风", (None,) * 3, observed_concertos=(
            note_rules.ObservedConcerto(0, (90011, 90012), (10, 25, 40, 55, 70)),))
        goods = (ShopGood(2, "note", 90013, 15, 200), ShopGood(4, "note", 90013, 5, 90))
        buy, small = (purchase_action(g.sid, g.price, note_id=g.note_id) for g in goods)
        leave = sim.Action("LEAVE")
        for restocks in (1, 0):
            state = replace(self.public.core, phase="SHOP", shopReturnPhase="END", restocks=restocks)
            root = inputs.JointRoot(state, (10, 25) + (0,) * 11, setup, goods)
            # 15 surplus notes can complete level 2. Five alone can only help before the final shelf.
            plans = list(action_plans(root, (buy, small, leave), 1.))
            expected = [(), (small,), (buy,)] if restocks else [(), (buy,)]
            self.assertEqual([basket for _, basket in plans], expected)

    def test_pool_codes_follow_all_owned_codes(self):
        state = replace(self.public.core, H=((1, 2, 6, 5, 1),),
                        pools=((0, 6), (0, 6), (), (), (), ()))
        facts = inputs.encode_facts(replace(self.public, core=state), None, 3, 1.)
        self.assertEqual(facts["potential"][:5].tolist(), [66, 67, 73, 74, 80])

    def test_support_order_does_not_change_the_input(self):
        """The model knows only parties whose first support has the higher targets."""
        source = sim.Source(rarity="common", roleMode="support_random", boundRole=3)
        core = replace(self.public.core, phase="PAGE", source=source, H=((1, 2, 6, 5, 1), (2, 1, 6, 3, 1), (3, 1, 6, 2, 1)),
                       pools=((6, 0, 0), (6, 0, 0), (6, 0), (6, 6, 6), (0, 0), (6, 1)),
                       offer=((True, 2, 2, 6, 0, 3, 0), (False, 3, 1, 6, 2, 3, 0), (True, 3, 2, 1, 0, 1, 1)))
        other = {1: 1, 2: 3, 3: 2}
        mirrored = replace(core, H=tuple((other[row[0]], *row[1:]) for row in core.H),
                           pools=core.pools[:2] + core.pools[4:] + core.pools[2:4],
                           offer=tuple((row[0], other[row[1]], *row[2:]) for row in core.offer))
        facts, swapped = (inputs.encode_facts(replace(self.public, core=state), None, 4, 1.) for state in (core, mirrored))
        self.assertEqual(facts["cards"][:, 1].tolist(), [2, 3, 3])
        self.assertEqual(facts.tobytes(), swapped.tobytes())

    def test_one_network_scores_new_catalogue_disc_at_each_multiplier(self):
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
        self.assertEqual(model.concerto_weight, 1)
        self.assertTrue(runtime.select_model({"concerto_weight": ""}))
        self.assertEqual(model.concerto_weight, 1)
        public = replace(self.public, setup=setup)
        scores = []
        for weight in (-1., 0., .1, 2., 5.):
            with self.subTest(weight=weight):
                self.assertTrue(runtime.select_model({"concerto_weight": str(weight)}))
                self.assertIs(runtime.model, model)
                actions = EVENT_ACTIONS[:-1]
                with patch.object(runtime.joint, "prepare_scoring", return_value=((public, belief, 1),)) as prepare:
                    decision = model.decide(public.core, actions)
                prepare.assert_called_once_with(public.core, None, shop_menu=None)
                values = decision.values
                self.assertEqual(tuple(row.action for row in values), actions)
                policy = [row.predicted_value for row in values]
                self.assertTrue(np.isfinite(policy).all())
                self.assertEqual(decision.selected, values[np.argmax(policy)])
                scores.append(policy)
                if weight == 0.:
                    np.testing.assert_allclose(policy, [74.11573, 74.92474, 74.04664], rtol=0, atol=1e-4)
                if weight == 2.:
                    # Independent CPU FP32 forward pass on the same ordered input and menu.
                    reference = [
                        [68.76109, 69.51873, 68.69893],
                        [10.924281, 11.007605, 10.906132],
                        [90.60966, 91.533936, 90.51119],
                    ]
                    actual = [[row.ordinary_return for row in values],
                              [row.concerto_return for row in values], policy]
                    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-4)
                    np.testing.assert_allclose(decision.expected_final_levels[1],
                        [2.454368, 1.845762, 2.849674, 1.694418, 2.020801, 2.142582], rtol=0, atol=1e-4)
        self.assertNotEqual(scores[0], scores[-1])

    def test_final_shop_scores_whole_orders_and_logs_only_the_chosen_basket(self):
        from unittest.mock import Mock
        from utils.logger import translate
        from custom.climb_tower_neural.decision_log import log_forecast
        from custom.climb_tower_neural.joint.shelf import ShopGood, purchase_action
        from custom.climb_tower_neural.value_model import ValueModel
        setup = note_rules.NoteSetup("水风", (None,) * 3, observed_concertos=(
            note_rules.ObservedConcerto(3, (90011, 90012), (10, 25, 40, 55, 70)),))
        # Five levels can move from an unmarked card to one at 1/6. The stock settles at 2, up from 1,
        # with five notes exchanged. The cheap basket keeps that level and spares the exchanges.
        held = ((1, 1, 0, 6, 1), (2, 1, 6, 1, 1))
        pools = ((6, 0), POOLS[1], (6, 0), *POOLS[3:])
        state = sim.PublicState(pools=pools, H=held, cap=84, phase="SHOP", floor=20, node=len(sim.ROUTE) + 1,
                                shopOrdinal=4, shopReturnPhase="END", restocks=0, coins=245)
        goods = (ShopGood(3, "note", 90011, 5, 45), ShopGood(6, "note", 90011, 15, 200))
        root = inputs.JointRoot(state, (20, 40) + (0,) * 11, setup, goods)
        notes = tuple(purchase_action(g.sid, g.price, note_id=g.note_id) for g in goods)
        actions = (*notes, sim.Action("LEAVE"))
        joint = Mock()
        joint.prepare_scoring.return_value = ((root, None, 1.),)
        model = ValueModel(joint=joint)
        model.concerto_weight = 0
        zero = model.decide(state, actions)
        self.assertEqual([row.purchases for row in zero.values], [()])
        model.concerto_weight = 1.5
        # One read contains the whole menu. Purchases are already part of its predictions.
        levels = np.full((3, 6), 7., np.float32)
        levels[:, 3] = (0, 0, 1)
        model.actor.read = Mock(wraps=model.actor.read)
        model.actor.decode = Mock(return_value=(np.zeros(3, np.float32), levels))
        order = model.decide(state, actions)
        model.actor.read.assert_called_once()
        facts, options = model.actor.read.call_args.args
        self.assertEqual(facts["concerto"][3].tolist(), [10, 1, 2, 0])
        self.assertEqual(options["basket"].tolist(), [0, 1, 3])
        self.assertEqual([row.expected_total for row in order.values], [15., 15., 16.5])
        self.assertEqual(order.selected.purchases, notes)
        self.assertEqual(order.expected_final_levels, (12, (3,)))
        logger = Mock()
        restock = sim.Action("RESTOCK", price=90)
        variants = tuple(replace(row, action=restock) for row in order.values)
        labels = dict(zip((*actions, restock), ("A", "B", "Leave", "Restock")))
        summary = translate("$agent.custom.action.climb_tower_neural.action_buy_notes_then", action="Restock")
        log_forecast(logger, replace(order, values=(*order.values, *variants)), 15., labels)
        text = logger.info.call_args.args[1]["options"]
        self.assertEqual(text.count(r"  \u000a"), 2)
        self.assertEqual(logger.info.call_args.args[1]["concerto"], "3")
        self.assertEqual(logger.info.call_args.args[1]["ordinary"], 12)
        self.assertIn("→ +1.50 A + B + Leave", text)
        self.assertIn(f"+1.50 {summary}", text)
        direct = replace(variants[0], predicted_value=4, expected_total=19.)
        log_forecast(logger, replace(order, selected=direct, values=(*order.values, direct, *variants[1:])), 15., labels)
        text = logger.info.call_args.args[1]["options"]
        self.assertIn("→ +4.00 Restock", text)
        self.assertIn(translate("$agent.custom.action.climb_tower_neural.action_buy_notes_then", action="Leave"), text)
        self.assertNotIn("A +", text)
        forecast = replace(order, expected_final_levels=(76., (1.2, 2.1, 3.2, 2., 1., 1.8)))
        log_forecast(logger, forecast, None, labels)
        key, args = logger.info.call_args.args
        self.assertIn("76+322211", translate(key, **args))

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
        tracker = SimpleNamespace(preset_data={"party": []})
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
        self.assertIsNone(notes.inventory_counts()[by_id[90011]])
        model = ValueModel(joint=joint)
        model.concerto_weight = 2
        actions = EVENT_ACTIONS[:-1]
        carried = model.decide(sample.core, actions)
        self.assertEqual(carried.concerto_weight, 2)

        # A carried forecast must not make the unread physical note good buyable.
        runtime.session.observe_shelf([Item(grid_num=1, internal_name=by_id[90011], quantity=5, price=90)],
                                      shop_visit_id="later")
        shelf = runtime.session.shelf_snapshot()
        menu = prepare_shop(sample.core, shelf, notes.purchase_inventory(),
            coins=90, restocks=0, refresh_cost=-1, enhancement_cost=120)
        self.assertEqual([action.kind for action in menu.actions], ["LEAVE"])
        reward = replace(sample.core, phase="PAGE", source=sim.Source("regular", "any", 0, "SHOP"))
        roots = joint.prepare_scoring(reward, None)
        self.assertEqual(roots[0][0].full_stock, menu.goods)

        updated = (sample.notes[0] + 1, *sample.notes[1:])
        observe(updated)
        roots = joint.prepare_scoring(sample.core, None)
        self.assertEqual(roots[0][0].notes, updated)
        recovered = model.decide(sample.core, actions)
        self.assertEqual(recovered.concerto_weight, 2)
        # No historical reading for this count means there is nothing to carry.
        notes.ledger.inventory.last_displayed_counts[by_id[90011]] = None
        observe((None, *sample.notes[1:]))
        roots = joint.prepare_scoring(sample.core, None)
        self.assertIsNone(roots[0][0].notes[0])
        for weight in (2, 0):
            model.concerto_weight = weight
            decision = model.decide(sample.core, actions)
            self.assertIn("note_inventory_incomplete", decision.input_issues)
            self.assertEqual(decision.concerto_weight, weight)
            ordinary, levels = decision.expected_final_levels
            self.assertTrue(np.isfinite((ordinary, *levels)).all())


if __name__ == "__main__":
    unittest.main()
