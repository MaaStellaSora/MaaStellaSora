"""Read tower pages and prepare note evidence for rewards and decisions."""
from .critic.rules import ROUTE
from .note_bag import read_full_inventory, read_setup_inventory
from .note_catalog import tower_from_melodies
from .note_ocr import configured_tower_melodies
from .note_page_reader import read_inventory_page, read_settlement_page


def observe_potential_reward(runtime, screen, *, core=False):
    """Apply the Tracker's source evidence before asking notes to close rewards."""
    tracker = runtime.require_tracker()
    source_basis = tracker.route.source_basis
    natural = (tracker.decision_route_ready and (core or source_basis in {
        "observed_natural_reward_route", "route_recovery_estimate"}))
    battle = None
    if natural:
        battles = sum(kind == "BATTLE" for kind, _floor, _arg in ROUTE[:tracker.state.node - 1])
        battle = battles, tracker.state.floor, source_basis or "observed_natural_reward_route"
    restored, frame = runtime.note_decisions.prepare_potential_reward(screen.context, screen.image,
        event_reward=tracker.event_reward_page, natural_battle=battle, core=core)
    if restored:
        screen.image = frame
    return restored


class NoteDecisionInventory:
    """Close known sources and prepare missing stock without owning the ledger."""

    def __init__(self, notes, logger):
        self.notes = notes
        self.logger = logger

    @staticmethod
    def _tower(context):
        tower = tower_from_melodies(configured_tower_melodies(context))
        if tower is None:
            raise StopIteration
        return tower

    def start(self, context, *, setup):
        self.notes.start(self._tower(context), setup=setup)

    def read_bag_setup(self, context):
        """Read the open bag and let the caller close it."""
        read = read_setup_inventory(context, self.notes.opening_inventory_scope(), tower=self._tower(context))
        return self.notes.accept_bag_setup(read, stopping=context.tasker.stopping)

    def _read_full_inventory(self, context, scope, *, source_page=None):
        return read_full_inventory(context, self.notes.inventory_read_scope(scope), logger=self.logger,
                                   concertos=self.notes.concertos or (), source_page=source_page)

    def read_purchase_inventory(self, context, melody):
        """Look up one stock count that the shop page does not show."""
        read = self._read_full_inventory(context, (melody,))
        self.notes.accept_bag_inventory(read, page="bag_detail")
        return read

    def _read_boundary(self, context, request):
        if request is None:
            return True, False
        read = self._read_full_inventory(context, request.scope)
        self.notes.accept_boundary_inventory(request, read)
        return read.restored, True

    def _read_bar(self, context, image, layout):
        observation = read_inventory_page(context, image, layout, self.notes.visible_melodies, self.logger)
        return None if context.tasker.stopping else observation

    def prepare_event_inventory(self, context):
        if not self.notes.event_spends_notes():
            return True, False
        request = self.notes.event_inventory_boundary("stable_event_menu", close_interval=False)
        restored, navigated = self._read_boundary(context, request)
        self.notes.prepare_event_payment()
        return restored, navigated

    def settlement(self, context, image):
        inventory, actual = read_settlement_page(context, image, self.notes.concertos)
        if not context.tasker.stopping:
            self.notes.accept_settlement(inventory, actual)

    def observe_result(self, context, image):
        if self.notes.observes_inventory:
            self.notes.observe_result(self._read_bar(context, image, "result"))

    def finish_result(self, context):
        """Settle the reward before the Pipeline leaves its result page."""
        restored, _ = self._read_boundary(context, self.notes.result_boundary())
        return restored

    def prepare_decision_inventory(self, context, image, kind, *, payment_visible=False, items=None, request=None):
        """Read at most one bag and return the actual frame accepted by its Pipeline."""
        scope = None
        use_result = False
        if request is None:
            if kind == "event":
                observation = self._read_bar(context, image, "event")
                if observation is not None:
                    # Keep the missed read on record. It cannot authorize a purchase or another reuse.
                    use_result = not payment_visible and self.notes.can_score_hidden_event(observation)
                    self.notes.publish_hud_inventory(observation, "event")
            request, read_menu = self.notes.prepare_menu_boundary(kind)
            if request is None and read_menu:
                if kind == "shop":
                    counts = self.notes.inventory_counts()
                    scope = tuple(dict.fromkeys(item.internal_name for item in items or ()
                        if not item.bought and item.internal_name.startswith("melody_of_")
                        and counts.get(item.internal_name) is None)) or None
                elif payment_visible:
                    scope = self.notes.missing_spend_scope()
        if context.tasker.stopping:
            return False, None
        if request is not None:
            scope = request.scope
        elif scope is None and (use_result or not self.notes.needs_decision_inventory()):
            return True, image
        deferred = request is None and scope is None and self.notes.defer_decision_inventory(kind)
        read = self._read_full_inventory(context, scope, source_page="potential" if kind == "potential" else None)
        if request is not None:
            self.notes.accept_boundary_inventory(request, read)
        elif scope is not None:
            self.notes.accept_bag_inventory(read)
        else:
            self.notes.accept_decision_bag(kind, read, deferred=deferred)
        return read.restored, read.returned_frame

    def prepare_potential_reward(self, context, image, *, event_reward=False, natural_battle=None, core=False):
        """Apply the offer's known source before the common decision inventory pass."""
        if event_reward:
            self.notes.confirm_event_potential_reward()
        needs_inventory = False
        if natural_battle is not None:
            battle_count, floor, source_basis = natural_battle
            needs_inventory = self.notes.observe_natural_battle(battle_count, floor=floor, source_basis=source_basis)
        if core:
            # The opening offer advances the source, using the game supply baseline.
            return True, image
        request = self.notes.battle_inventory_boundary("stable_natural_potential") if needs_inventory else None
        return self.prepare_decision_inventory(context, image, "potential", request=request)
