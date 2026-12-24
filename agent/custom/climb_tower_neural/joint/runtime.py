"""Build immutable joint-model roots from the existing Maa run facts.

The opening supply and inventory belong to NoteLedger; shelf generations and
physical purchases to RunSession. This adapter owns only the public note
posterior and never creates another potential tracker or wallet.
"""
from dataclasses import replace
import json

from ..critic.vendor import stella_sim as sim
from ..note_catalog import melodies_by_id, note_ids
from ..paths import data_path
from .history import JointHistory, JointObservationIncomplete
from .inputs import JointRoot
from .note_kernel import pools_for
from .note_rules import NOTE_IDS, NoteSetup, ObservedConcerto, concerto_slot, load_rules
from .shelf import PreparedShop, project_shelf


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


def _by_note_id(counts):
    return tuple(counts.get(melodies_by_id()[note]) for note in NOTE_IDS)


class JointRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.melody_ids = note_ids()
        self.elements = json.loads(data_path("joint_character_elements.json").read_text(encoding="utf-8"))["elements"]
        self.reset()

    def reset(self):
        self.history = JointHistory(self.melody_ids)

    def observe_interval(self, interval):
        self.history.append(interval)

    def _setup(self):
        """Return the run's note setup and its complete opening supply."""
        notes = self.runtime.notes
        opening = notes.inventory.initial_inventory()
        if not opening.complete:
            raise JointObservationIncomplete("本局开局供应尚未完整确认")
        observed = notes.setup or {}
        by_slot = {row["slot"]: row.get("id") for row in observed.get("main_discs", ())}
        discs = tuple(by_slot.get(slot) for slot in range(1, 4))
        party = self.runtime.require_tracker().preset_data["party"]
        lead = next((member["character_id"] for member in party if member["role"] == 1), None)
        setup = NoteSetup(tower=opening.tower, main_disc_ids=discs, lead_element=self.elements.get(str(lead)),
                          observed_concertos=tuple(_observed_concertos(observed.get("concertos", ()))))
        # A complete list is exhaustive, including absent off-tower types.
        return setup, tuple(count or 0 for count in _by_note_id(opening.counts))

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

    def prepare_scoring(self, core, routes, *, shop_menu: PreparedShop | None = None):
        """Return every compatible root with its posterior and mass, or raise the diagnosis for pure scoring."""
        setup, initial = self._setup()
        # Only scoring can carry a count across a missed read. Purchases and
        # reward history still consume the ledger's actual observations.
        notes = _by_note_id(self.runtime.notes.inventory_counts(carry_last_displayed=True))
        shelf = shop_menu.shelf if shop_menu is not None else self.runtime.session.shelf_snapshot()
        setups = self._setup_hypotheses(setup, shelf)
        roots = []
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
            for candidate, setup_probability in setups:
                belief, likelihood = self.history.belief(candidate, initial, state.floor)
                if belief is None or likelihood <= 0:
                    continue
                if belief.completed_battles != completed:
                    # The Actor consumes these as explicit history inputs. Missing
                    # reward evidence cannot masquerade as an unplayed battle.
                    continue
                root = JointRoot(core=state, notes=notes, setup=candidate, full_stock=goods if shopping else (),
                                 shelf_generation=shelf.generation, shelf_cause=shelf.cause)
                roots.append((root, belief, float(route_probability) * setup_probability * likelihood))
        if not roots:
            raise JointObservationIncomplete("当前音符变化缺少已过战斗的完整记录，或与已确认自然战斗路线不相容")
        if None in notes:
            raise JointObservationIncomplete("note_inventory_incomplete")
        return tuple(roots)
