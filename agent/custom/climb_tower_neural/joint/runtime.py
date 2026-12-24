"""Build immutable joint-model roots from the existing Maa run facts.

Inventory belongs to NoteLedger; shelf generations and physical purchases to
RunSession. This adapter owns only the public note posterior and never creates
another potential tracker or wallet.
"""
from dataclasses import replace
from functools import lru_cache
import json

from ..critic.vendor import stella_sim as sim
from ..note_catalog import TOWER_NAMES, melodies_by_id, note_ids
from .adapter import PreparedShop
from .history import JointHistory, JointObservationIncomplete
from .shelf import project_shelf
from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.note_kernel import pools_for
from .vendor.actor.NeuralNetwork.trainer.stella.note_rules import (
    NOTE_IDS, NoteSetup, ObservedConcerto, concerto_slot, load_rules,
)
from ..language import catalog_name_field
from ..preset_tool import character_id_from_name
from ..paths import data_path


@lru_cache(maxsize=1)
def _character_elements():
    return json.loads(data_path("joint_character_elements.json").read_text(encoding="utf-8"))["elements"]


def _observed_concertos(cards):
    """Use only positioned cards that the catalogue does not already supply."""
    rules = load_rules()
    for card in cards:
        position = card.get("model_concerto_position")
        if position is None or not card["requirements_complete"]:
            continue
        need = card["displayed_need"]
        if len(set(need.values())) != 1:
            continue
        key = (len(need), card["displayed_need_level"], next(iter(need.values())))
        if curve := rules.uniform_curves.get(key):
            notes = tuple(sorted(note_ids()[name] for name in need))
            yield ObservedConcerto(concerto_slot(*position), notes, curve)


class JointRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.melody_ids = note_ids()
        self.elements = _character_elements()
        self.reset()

    def reset(self):
        self.history = JointHistory(self.melody_ids)
        self.tower = None
        self.initial = None
        self.setup_complete = False

    def begin_inventory(self, inventory):
        self.reset()
        self.tower = inventory.tower
        self.setup_complete = inventory.complete
        # A complete list is exhaustive, including absent off-tower types.
        ordered = tuple(inventory.counts.get(melodies_by_id()[note]) for note in NOTE_IDS)
        self.initial = tuple(0 if inventory.complete and value is None else value for value in ordered)

    def observe_interval(self, interval):
        self.history.append(interval)

    def decision_context(self, _kind, payload):
        if "shelf_view" not in payload:
            payload = dict(payload, shelf_view=self.runtime.session.shelf_snapshot())
        return payload

    def inventory_by_id(self, *, carry_last_displayed=False):
        values = self.runtime.notes.inventory_counts(carry_last_displayed=carry_last_displayed)
        return {note: values.get(melody) for melody, note in self.melody_ids.items()}

    def _setup(self):
        notes = self.runtime.notes
        setup = notes.setup or {}
        by_slot = {row["slot"]: row.get("id") for row in setup.get("main_discs", ())}
        discs = tuple(by_slot.get(slot) for slot in range(1, 4))
        tracker = self.runtime.require_tracker()
        lead = next((member for member in tracker.preset_data["party"] if int(member["role"]) == 1), None)
        character = lead.get("character_id") if lead else None
        element = self.elements.get(str(character))
        if element is None and lead:
            language = tracker.preset_data.get("language")
            character = character_id_from_name(lead.get(catalog_name_field(language)), language)
            element = self.elements.get(str(character))
        if not self.setup_complete or self.initial is None or any(value is None for value in self.initial):
            raise JointObservationIncomplete("本局开局供应尚未完整确认")
        return NoteSetup(tower=TOWER_NAMES[self.tower], main_disc_ids=discs, lead_element=element,
            observed_concertos=tuple(_observed_concertos(setup.get("concertos", ()))))

    def _setup_hypotheses(self, setup, shelf):
        """Marginalise an uncatalogued lead without changing its local card identity."""
        if setup.lead_element is not None:
            return ((setup, 1.0),)
        # The session keeps physical samples across visits and partial reads;
        # a price read failure must not erase already observed note types.
        note_counts = {self.melody_ids[name]: count
            for name, count in shelf.type_counts.items() if name in self.melody_ids}
        classes = {}
        for element in range(1, 7):
            candidate = replace(setup, lead_element=element)
            pools = pools_for(candidate)
            if pools not in classes:
                classes[pools] = (candidate, [])
            classes[pools][1].append(element)
        count = sum(note_counts.values())
        return tuple((candidate, len(elements) / 6 * len(pools.D) ** -count)
            for pools, (candidate, elements) in classes.items()
            if set(note_counts).issubset({NOTE_IDS[index] for index in pools.D}))

    def prepare_scoring(self, core, decision_context, routes, *, concerto_weight, shop_menu: PreparedShop | None = None):
        """Return the joint roots or the research diagnosis for pure scoring."""
        from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.world import (
            JointRoot,
        )

        setup = self._setup()
        context = decision_context
        # Only scoring can carry a count across a missed read. Purchases and
        # reward history still consume the ledger's actual observations.
        inventory = self.inventory_by_id(carry_last_displayed=True)
        notes = tuple(inventory[note] for note in NOTE_IDS)
        shelf = shop_menu.shelf if shop_menu is not None else context["shelf_view"]
        setups = self._setup_hypotheses(setup, shelf)
        candidates = []
        goods = None
        for state, route_probability in routes or ((core, 1.0),):
            shopping = state.phase == "SHOP" or (state.source is not None
                and state.source.returnPhase == "SHOP")
            if shopping and goods is None:
                # A reward can return to the shop after the completed purchase has updated the shelf.
                shelf_projection = shop_menu.projection if state.phase == "SHOP" else project_shelf(shelf.items)
                goods = shelf_projection.joint_goods()
            completed = tuple(floor for kind, floor, _ in sim.ROUTE[:state.node - 1]
                              if kind == "BATTLE")
            for setup, setup_probability in setups:
                belief, likelihood = self.history.belief(setup, self.initial, state.floor)
                if belief is None or likelihood <= 0:
                    continue
                if belief.completed_battles != completed:
                    # The Actor consumes these as explicit history inputs. Missing
                    # reward evidence cannot masquerade as an unplayed battle.
                    continue
                candidates.append((state, setup, belief, goods if shopping else (),
                    float(route_probability) * setup_probability * likelihood))
        if not candidates:
            raise JointObservationIncomplete("当前音符变化缺少已过战斗的完整记录，或与已确认自然战斗路线不相容")
        if None in notes:
            return None, "note_inventory_incomplete"
        if concerto_weight == 0:
            return None, None
        roots = []
        for state, setup, belief, goods, mass in candidates:
            public = JointRoot(core=state, notes=notes, setup=setup,
                concerto_weight=concerto_weight, full_stock=goods,
                shelf_generation=shelf.generation, shelf_cause=shelf.cause,
                event_menu_complete=bool(context.get("full_visible_menu", True)))
            roots.append((public, belief, mass))
        return tuple(roots), None
