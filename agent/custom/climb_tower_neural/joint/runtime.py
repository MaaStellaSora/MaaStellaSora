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
from .adjustment import concerto_adjustment, potential_adjustment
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
        """Return the run's note setup and the opening supply available for history replay."""
        notes = self.runtime.notes
        opening = notes.inventory.initial_inventory()
        observed = notes.setup or {}
        by_slot = {row["slot"]: row.get("id") for row in observed.get("main_discs", ())}
        discs = tuple(by_slot.get(slot) for slot in range(1, 4))
        party = self.runtime.require_tracker().preset_data["party"]
        lead = next((member["character_id"] for member in party if member["role"] == 1), None)
        setup = NoteSetup(tower=opening.tower, main_disc_ids=discs, lead_element=self.elements.get(str(lead)),
                          observed_concertos=tuple(_observed_concertos(observed.get("concertos", ()))))
        # A complete list is exhaustive, including absent off-tower types.
        initial = tuple(count or 0 for count in _by_note_id(opening.counts)) if opening.complete else None
        return setup, initial

    def settlement_adjustments(self):
        tracker = self.runtime.require_tracker()
        concertos = None
        final = self.runtime.notes.inventory.snapshot
        if final["page"] == "settlement" and final["complete"]:
            setup, _ = self._setup()
            # The settlement bar includes all held off-tower notes. Unlisted types are empty.
            counts = tuple(count or 0 for count in _by_note_id(final["counts"]))
            concertos = concerto_adjustment(
                setup, counts, tracker.preset_data["language"], displayed_groups=len(self.runtime.notes.concertos or ()))
        return potential_adjustment(tracker), concertos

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
        compatible = tuple((candidate, len(elements) / 6 * len(pools.D) ** -count)
            for pools, (candidate, elements) in classes.items()
            if set(note_counts).issubset({NOTE_IDS[index] for index in pools.D}))
        return compatible or tuple((candidate, len(elements) / 6) for candidate, elements in classes.values())

    def prepare_scoring(self, core, routes, *, shop_menu: PreparedShop | None = None):
        """Condition on observed drops when possible. A history gap masks only the posterior."""
        setup, initial = self._setup()
        notes = _by_note_id(self.runtime.notes.inventory_counts(carry_last_displayed=True))
        shelf = shop_menu.shelf if shop_menu is not None else self.runtime.session.shelf_snapshot()
        setups = self._setup_hypotheses(setup, shelf)
        goods = shop_menu.goods if shop_menu is not None else project_shelf(shelf.items)
        roots, unconditioned = [], []
        for state, route_probability in routes or ((core, 1.0),):
            # The training root exits the last store directly. Live navigation still advances the route.
            if state.shopOrdinal == 4:
                state = replace(state, shopReturnPhase="END")
            completed = tuple(floor for kind, floor, _ in sim.ROUTE[:state.node - 1] if kind == "BATTLE")
            exhausted = self.history.surprise_exhausted(completed)
            for candidate, setup_probability in setups:
                root = JointRoot(state, notes, candidate, goods, exhausted)
                mass = float(route_probability) * setup_probability
                unconditioned.append((root, None, mass))
                if initial is None:
                    continue
                try:
                    belief, likelihood = self.history.belief(candidate, initial, state.floor)
                except JointObservationIncomplete:
                    continue
                if belief is not None and likelihood > 0 and belief.completed_battles == completed:
                    roots.append((root, belief, mass * likelihood))
        return tuple(roots or unconditioned)
