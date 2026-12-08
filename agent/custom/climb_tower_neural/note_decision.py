from .note_interval import NoteEffect
def observe_potential_reward(runtime, screen, *, core=False):
    """Apply the Tracker's source evidence before asking notes to close rewards."""
    notes = runtime.notes
    if not notes.observes_inventory:
        return True, False
    tracker = runtime.require_tracker()
    source_basis = (tracker.route.source_observation or {}).get("basis")
    natural = (tracker.decision_route_ready and (core or source_basis in {
        "observed_natural_reward_route", "route_recovery_estimate"}))
    battle = None
    if natural:
        battles = sum(kind == "BATTLE" for kind, _floor, _arg in ROUTE[:tracker.state.node - 1])
        battle = battles, tracker.state.floor, source_basis or "observed_natural_reward_route"
    restored, navigated = runtime.note_decisions.prepare_potential_reward(screen.context, screen.image,
        event_reward=tracker.event_reward_page, natural_battle=battle, core=core)
    def before_event(self, context, *, choice="", consequence="", note_effect=None, **source):
        if not self.notes.observes_inventory:
            return
        effect = NoteEffect.from_observation(note_effect) if note_effect is not None else None
        spends = effect is not None and effect.operation == "spend"
        self.notes.before_event(choice=choice, consequence=consequence, effect=effect, spends=spends, **source)

    def prepare_event_inventory(self, context):
        if not self.notes.event_spends_notes():
            return True, False
        request = self.notes.event_inventory_boundary("stable_event_menu", close_interval=False)
        restored, navigated = self._read_boundary(context, request)
        self.notes.prepare_event_payment()
        return restored, navigated
    def prepare_decision_inventory(self, context, image, kind, *, payment_visible=False, items=None):
        restored, navigated = self._prepare_menu_inventory(
            context, image, kind, payment_visible=payment_visible, items=items)
        if not restored or context.tasker.stopping:
            return restored, navigated
        if not navigated and self.notes.needs_decision_inventory():
            deferred = self.notes.defer_decision_inventory(kind)
            read = self._read_full_inventory(context, None)
            return self.notes.accept_decision_bag(kind, read, deferred=deferred), True
        return restored, navigated

    def _prepare_menu_inventory(self, context, image, kind, *, payment_visible, items):
        """Settle past changes before scoring, never an unclicked action."""
        if not self.notes.observes_model_inventory:
            return True, False
        if kind == "event":
            observation = self.read_hud_inventory(context, image, "event")
            if observation is not None:
                self.notes.publish_hud_inventory(observation, "event")
        def menu_inventory():
            if kind == "shop":
                counts = self.notes.inventory_counts()
                missing = tuple(dict.fromkeys(item.internal_name for item in items or ()
                    if not item.bought and item.internal_name.startswith("melody_of_")
                    and counts.get(item.internal_name) is None))
                if missing:
                    result = self.read_bag_inventory(context, missing)
                    return result["page_restored"], True
                return True, False
            return self.prepare_spend_inventory(context) if payment_visible else (True, False)

        request, read_menu_inventory = self.notes.prepare_menu_boundary(kind)
        restored, navigated = self._read_boundary(context, request)
        if not restored or not read_menu_inventory:
            return restored, navigated
        restored, extra_navigation = menu_inventory()
        return restored, navigated or extra_navigation

    def prepare_potential_reward(self, context, image, *, event_reward=False, natural_battle=None, core=False):
        """Apply the offer's known source before the common decision inventory pass."""
        if not self.notes.observes_inventory:
            return True, False
        if event_reward:
            self.notes.confirm_event_potential_reward()
        needs_inventory = False
        if natural_battle is not None:
            battle_count, floor, source_basis = natural_battle
            needs_inventory = self.notes.observe_natural_battle(battle_count, floor=floor, source_basis=source_basis)
        if core:
            # The opening offer advances the source, using the game supply baseline.
            return True, False
        if needs_inventory:
            restored, navigated = self.complete_battle_inventory(context, page="stable_natural_potential")
            if navigated or not restored:
                return restored, navigated
        return self.prepare_decision_inventory(context, image, "potential")

    def complete_battle_inventory(self, context, *, page):
        """Close a natural reward from current evidence, reading only missing stock."""
        return self._read_boundary(context, self.notes.battle_inventory_boundary(page))

    def prepare_spend_inventory(self, context):
        scope = self.notes.missing_spend_scope()
        if scope is None:
            return True, False
        result = self.read_bag_inventory(context, scope)
        # Missing counts downgrade this decision; restoration owns click safety.
        return result["page_restored"], True

    def complete_event_inventory(self, context, *, page, close_interval=True):
        """Close a pending observation when possible; report restoration and navigation."""
        request = self.notes.event_inventory_boundary(page, close_interval=close_interval)
        return self._read_boundary(context, request)
