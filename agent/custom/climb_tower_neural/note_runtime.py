"""Apply observed note facts to the run ledger and publish its conclusions."""
import uuid

from .critic.rules import BATTLE_ROUTE
from .note_catalog import MELODIES
from .note_interval import ClosedNoteInterval, NoteEventChoice
from .note_ledger import NoteBoundaryOutcome, NoteBoundaryRead, NoteLedger
from .note_research_projection import NoteResearchRecords


class NoteRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.collector = runtime.collector
        self.records = NoteResearchRecords(self.collector, runtime.logger)
        self.ledger = NoteLedger()
        self.setup = None
        self.floor = None
        self.in_shop = False

    @property
    def inventory(self):
        return self.ledger.inventory

    @property
    def unread_reason(self):
        """Why the latest read attempt is unusable, even while the ledger retains older counts."""
        latest = self.inventory.latest_read
        return None if latest.complete else latest.failure

    def read_unavailable(self, reason):
        """Invalidate the latest read attempt without inventing inventory facts."""
        self.inventory.record_attempt(None, reason)

    def purchase_balance(self, melody):
        """A physical purchase needs the latest read, never a carried forecast."""
        return self.purchase_inventory().get(melody)

    def purchase_inventory(self):
        return self.inventory.purchase_counts()

    def accept_bag_inventory(self, read, *, page=None):
        self._accept_inventory_read(read, page=page)

    def accept_decision_bag(self, kind, read, *, deferred):
        """Keep the accounting baseline frozen while an unconfirmed reward is pending."""
        self._accept_inventory_read(read, defer_boundary=deferred)
        if not deferred and read.restored and read.complete:
            self.finish("before_" + kind + "_decision")

    def inventory_read_scope(self, scope=None):
        # A menu may need extra stock for scoring without changing a pending interval.
        if scope is None:
            scope = self.ledger.spend_scope()
        return tuple(dict.fromkeys((*scope, *self._unknown_melodies())))

    def _accept_inventory_read(self, read, *, defer_boundary=False, page=None, **fields):
        failure = "note_inventory_incomplete"
        if read.observation is None:
            self.read_unavailable(failure)
        elif defer_boundary:
            self.inventory.stage_read(read.observation, failure=failure)
        else:
            self.publish_inventory(read.observation, page=page or read.page, failure=failure, **fields)

    def _unknown_melodies(self):
        counts = self.inventory_counts()
        return tuple(melody for melody in MELODIES if counts.get(melody) is None)

    def reset(self):
        self.ledger, self.setup, self.floor = NoteLedger(), None, None
        self.records.clear()
        self.in_shop = False

    def inventory_counts(self, *, carry_last_displayed=False):
        """Shared decision counts, carrying only still-valid off-tower facts."""
        if not self.ledger.started:
            return {}
        return self.inventory.decision_counts(carry_last_displayed=carry_last_displayed)

    def _publish(self, *observations, **fields):
        for observation in observations:
            if observation is None:
                continue
            if isinstance(observation, ClosedNoteInterval) and observation.history_sources:
                self.runtime.joint.observe_interval(observation)
            self.records.publish(observation, self.ledger.closed_battle_count, **fields)

    def publish_inventory(self, observation, *, page, event_result=False, failure=None, **fields):
        operation = self.runtime.session.current_action_links["operation_id"] if self.in_shop else None
        facts = self.ledger.observe(observation, page=page, event_result=event_result,
                                    purchase_operation=operation, failure=failure)
        self._publish(facts, **fields)

    def start(self, tower, *, setup):
        self.reset()
        self.setup, self.floor = setup, 1
        supply = dict(counts=self.setup["starting_supply"], readings=self.setup["readings"],
                      conflicts=self.setup["conflicts"], complete=self.setup["supply_complete"])
        self._publish(self.ledger.begin_run(supply, tower))
        self.records.emit("note_setup_observed", **self.setup,
                            probability_eligible=self.setup["complete"])
        # The first result compares starting supply with inventory after both rewards.
        self._publish(*self.ledger.begin_battle("battle_1", floor=1, floor_source="new_run_start", opening_included=True))
        self.runtime.logger.debug("Initial note supply: %(starting_supply)s", {
            "starting_supply": self.setup["starting_supply"],
        })

    def opening_inventory_scope(self):
        return self.inventory_read_scope((*self.inventory.visible_melodies, *self.inventory.unresolved_spend_extras()))

    def accept_bag_setup(self, read, *, stopping):
        # Keep the first core offer's snapshot separate from the opening supply.
        observed, inventory = read.setup, read.inventory
        if stopping or observed is None:
            self.read_unavailable("note_setup_incomplete")
            return
        failure = "note_inventory_incomplete"
        if not inventory.restored:
            self.inventory.record_attempt(inventory.observation, failure)
            raise ValueError("背包音符明细未关闭")
        self.inventory.stage_read(inventory.observation, opening_page=inventory.page, failure=failure)
        self.setup.update(((key, value) for key, value in observed.items() if key not in {"inventory", "complete"}),
                          bag_setup_complete=observed["complete"])
        if not (observed["complete"] and self.setup["supply_complete"]):
            self.read_unavailable("note_setup_incomplete")
        self.records.emit("note_bag_setup_observed", **observed)

    def _tracker_floor(self):
        """Read an action's confirmed route position without creating HUD evidence."""
        tracker = self.runtime.tracker
        return tracker.state.floor if tracker is not None and tracker.decision_route_ready else None

    def _battle(self, floor, *, source_basis=None):
        operation_id = f"battle_{floor}" if floor is not None else f"battle_unknown_{uuid.uuid4().hex}"
        self._publish(*self.ledger.begin_battle(operation_id, floor=floor, natural=True,
            floor_source=source_basis or "floor_pending_route_confirmation",
            source_basis=source_basis or "natural_reward_result"))
        self.in_shop = False
        if floor is not None:
            self.floor = floor

    @property
    def observes_inventory(self):
        """A confirmed run has its supply baseline; earlier pages have nothing to compare with."""
        return self.ledger.started

    @property
    def visible_melodies(self):
        return self.inventory.visible_melodies

    def publish_hud_inventory(self, observation, layout):
        failure = "note_bar_incomplete"
        if not observation.get("bar_present", False):
            self.inventory.record_attempt(observation, failure)
            self.records.emit("note_inventory_skipped", page=layout, reason=observation.get("bar_reason"), floor=None)
            return None
        if layout == "result" and not self.in_shop and self.ledger.opens_battle_on_result(observation):
            # The Tracker still holds the previous floor when the reward appears.
            self._battle(None)
        self.publish_inventory(observation, page=layout, failure=failure, last_confirmed_floor=self.floor)
        return observation

    def observe_result(self, observation):
        if observation is not None:
            observation = self.publish_hud_inventory(observation, "result")
        self.ledger.record_result(observed=observation is not None)

    def result_boundary(self):
        """Settle the accepted result page once, or request the stock it could not show."""
        result = self.ledger.take_result()
        if result is None:
            return None
        if result.source == "battle":
            return self.battle_inventory_boundary("stable_battle_reward")
        return self.event_inventory_boundary("stable_battle_reward", close_interval=result.closes_interval)

    def can_score_hidden_event(self, observation):
        """Reuse a settled result only while preparing a menu that shows no inventory row."""
        if (not self.ledger.reward_closed or self.ledger.pending_source is not None or self.in_shop
                or observation.get("bar_present") is not False
                or observation.get("bar_reason") != "no_ordered_inventory_row"
                or observation.get("bar_evidence", {}).get("candidates") != []
                or observation.get("readings") or observation.get("conflicts")
                or observation.get("incomplete") or observation.get("unresolved_regions")
                or any(value is not None for value in observation.get("counts", {}).values())):
            return False
        latest = self.inventory.latest_read.inventory
        snapshot = self.inventory.snapshot
        return (snapshot["page"] == "result" and snapshot["complete"]
                and latest is not None and latest.inventory_revision == self.inventory.revision
                and latest.observation is snapshot and self.inventory.decision_observation() is snapshot
                and tuple(observation.get("scope_melodies", ())) == self.visible_melodies
                and not self.needs_decision_inventory())

    def needs_decision_inventory(self):
        return self.ledger.started and (not self.inventory.latest_read.complete or bool(self._unknown_melodies()))

    def defer_decision_inventory(self, kind):
        return self.ledger.defer_decision_inventory(kind)

    def _boundary_read(self, outcome: NoteBoundaryOutcome) -> NoteBoundaryRead | None:
        if isinstance(outcome, ClosedNoteInterval):
            self._publish(outcome)
            return None
        return outcome

    def prepare_menu_boundary(self, kind):
        outcome, read_menu = self.ledger.prepare_menu_boundary(kind)
        return self._boundary_read(outcome), read_menu

    def confirm_event_potential_reward(self):
        self._publish(self.ledger.confirm_event_potential_reward())

    def confirm_battle_route(self, battle_count):
        """Link separately captured rewards once their ordered route is confirmed."""
        if self.ledger.started:
            self.records.confirm_battle_route(battle_count, self.ledger.closed_battle_count)

    def observe_natural_battle(self, battle_count, *, floor, source_basis):
        """Use the route position only for the battle at that position."""
        self.confirm_battle_route(battle_count)
        accounted = self.ledger.closed_battle_count + self.ledger.pending_battle_count()
        if battle_count == accounted + 1:
            self._battle(floor, source_basis=source_basis)
        elif battle_count == accounted and self.ledger.locate_pending_battle(floor, source_basis):
            self.floor = floor
        pending = self.ledger.pending_battle_count()
        return pending > 0 and battle_count == self.ledger.closed_battle_count + pending

    def begin_purchase(self, operation_id, before_count, *, note_id, quantity, slot):
        if not self.ledger.started:
            return
        self.finish("before_note_purchase")
        self._shop_location(True)
        self._publish(*self.ledger.begin_purchase(operation_id, before_count,
            note_id=note_id, quantity=quantity, slot=slot, floor=self._tracker_floor()))

    def purchase_inventory_matches(self, operation_id):
        return self.ledger.purchase_inventory_matches(operation_id)

    def complete_purchase(self, operation_id, melody, *, debited, target_confirmed):
        """A debit owns the slot even when its resulting inventory is unread."""
        self.ledger.record_purchase_debit(operation_id, confirmed=debited)
        if not debited:
            return
        if target_confirmed:
            self.finish("note_purchase_confirmed")
        else:
            self.publish_inventory(
                {"counts": {melody: None}, "scope_melodies": [melody],
                 "missing": [melody], "complete": False}, page="purchase_unread",
                failure="note_purchase_inventory_unconfirmed")

    def before_event(self, event_id, selection: NoteEventChoice, *, floor):
        """Close what this menu already settles, then keep the selected option as the next source."""
        self._publish(self.ledger.close_before_event())
        if floor is not None:
            self.confirm_battle_route(sum(battle_floor <= floor for battle_floor in BATTLE_ROUTE))
        self.in_shop = False
        self._publish(*self.ledger.begin_event(event_id, selection, floor=floor))

    def battle_inventory_boundary(self, page):
        return self._boundary_read(self.ledger.battle_inventory_boundary(page))

    def missing_spend_scope(self):
        return self.ledger.missing_spend_scope()

    def accept_boundary_inventory(self, request, read):
        self._accept_inventory_read(read, event_result=request.purpose == "event_reward",
                                    floor=None, floor_complete=False, last_confirmed_floor=self.floor)
        complete = read.complete
        if read.observation is not None and request.close_reason is not None:
            complete = self.finish(request.close_reason, reward=True) is not None
        self.records.bag_read(request, read, complete)

    def event_inventory_boundary(self, page, *, close_interval):
        return self._boundary_read(self.ledger.event_inventory_boundary(page, close_interval=close_interval))

    def event_spends_notes(self):
        return self.ledger.started and self.ledger.event_spends_notes()

    def prepare_event_payment(self):
        self._publish(*self.ledger.prepare_event_payment())

    def confirm_event_choice(self, *, event_id=None, result_after_click=False):
        if self.ledger.started:
            self.ledger.confirm_event_choice(event_id=event_id, result_after_click=result_after_click)

    def enter_shop(self):
        self.finish("shop_entry")
        self._shop_location(True)

    def after_shop(self):
        self.finish("shop_exit")
        self._shop_location(False)

    def _shop_location(self, in_shop):
        self.in_shop = in_shop
        self.ledger.reward_closed = False

    def finish(self, reason, *, final=False, reward=False):
        if not self.ledger.started:
            return None
        closed = self.ledger.finish_pending(reason=reason, final=final, reward=reward)
        self._publish(closed)
        return closed

    @property
    def concertos(self):
        return self.setup.get("concertos") if self.setup else None

    def accept_settlement(self, inventory, actual):
        inventory = self.publish_hud_inventory(inventory, "settlement")
        actual["score_and_concertos_complete"] = actual["complete"]
        snapshot = self.inventory.snapshot
        actual["inventory_complete"] = bool(inventory and inventory["complete"] and snapshot["complete"])
        actual["complete"] = actual["score_and_concertos_complete"] and actual["inventory_complete"]
        self.finish("settlement", final=True)
        self.records.emit("note_settlement_observed", **actual,
            counts=inventory["counts"] if inventory else None,
            scope_melodies=list(snapshot["scope_melodies"]) if inventory else [])
