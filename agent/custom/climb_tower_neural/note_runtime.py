"""Apply observed note facts to the run ledger and publish its conclusions."""
import uuid

from .critic.rules import BATTLE_ROUTE
from .note_catalog import MELODIES
from .note_inventory import NoteReadAttempt
from .note_boundary import NoteBoundaryOutcome, NoteBoundaryRead
from .note_interval import ClosedNoteInterval, NoteEventChoice
from .note_ledger import NATURAL_REWARD_OBSERVATION, NoteLedger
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

    def input_status(self):
        """Latest read attempt, not the completeness of a retained ledger cache."""
        return self.ledger.inventory.latest_read.record()

    def read_unavailable(self, reason):
        """Invalidate the latest read attempt without inventing inventory facts."""
        self.ledger.inventory.record_attempt(None, NoteReadAttempt(reason))

    def purchase_balance(self, melody):
        """A physical purchase needs the latest read, never a carried forecast."""
        return self.purchase_inventory().get(melody)

    def purchase_inventory(self):
        return self.ledger.purchase_counts()

    def accept_bag_inventory(self, read, *, defer_boundary=False, page=None):
        """Keep the accounting baseline frozen while an unconfirmed reward is pending."""
        self._accept_inventory_read(read, defer_boundary=defer_boundary, page=page)
        return dict(counts=read.usable_counts, complete=read.complete, page_restored=read.restored)

    def accept_decision_bag(self, kind, read, *, deferred):
        result = self.accept_bag_inventory(read, defer_boundary=deferred)
        if not deferred and read.restored and read.complete:
            self.finish("before_" + kind + "_decision")
        return result["page_restored"]

    def inventory_read_scope(self, scope=None):
        # A menu may need extra stock for scoring without changing a pending interval.
        if scope is None:
            scope = self.ledger.spend_scope()
        return tuple(dict.fromkeys((*scope, *self._unknown_melodies())))

    def _accept_inventory_read(self, read, *, defer_boundary=False, page=None, **fields):
        attempt = NoteReadAttempt("note_inventory_incomplete", bag_restored=read.restored)
        if read.observation is None:
            self.ledger.inventory.record_attempt(None, attempt)
        elif defer_boundary:
            self.ledger.stage_inventory(read.observation, attempt=attempt)
        else:
            self.publish_inventory(read.observation, page=page or read.page, attempt=attempt, **fields)

    def _unknown_melodies(self):
        counts = self.inventory_counts()
        return tuple(melody for melody in MELODIES if counts.get(melody) is None)

    @property
    def observes_model_inventory(self):
        return bool(getattr(self.runtime, "requires_notes", False)) and self.ledger.started

    @property
    def enabled(self):
        return self.collector.enabled or bool(getattr(self.runtime, "requires_notes", False))

    @property
    def observing(self):
        return self.enabled and self.runtime.session.run_confirmed

    def reset(self):
        self.ledger, self.setup, self.floor = NoteLedger(), None, None
        self.records.clear()
        self.in_shop = False

    def inventory_counts(self, *, carry_last_displayed=False):
        """Shared decision counts, carrying only still-valid off-tower facts."""
        if not self.ledger.started:
            return {}
        return self.ledger.decision_counts(carry_last_displayed=carry_last_displayed)

    def _publish(self, *observations, **fields):
        for observation in observations:
            if observation is None:
                continue
            if isinstance(observation, ClosedNoteInterval):
                joint = getattr(self.runtime, "joint", None)
                if joint is not None and observation.history_sources:
                    joint.observe_interval(observation)
            self.records.publish(observation, self.ledger.closed_battle_count, **fields)

    def publish_inventory(self, observation, *, page, event_result=False, attempt=None, **fields):
        operation = self.runtime.session.current_action_links["operation_id"] if self.in_shop else None
        facts = self.ledger.observe(observation, page=page, event_result=event_result,
                                    purchase_operation=operation, attempt=attempt)
        self._publish(facts, **fields)

    def accept_start_setup(self, setup):
        self.ledger.inventory.record_attempt(dict(complete=setup["supply_complete"]),
                                             NoteReadAttempt("starting_supply_incomplete"))

    def start(self, tower, *, setup):
        self.records.clear()
        self.in_shop, self.floor = False, 1
        self.setup = setup
        supply = dict(counts=self.setup["starting_supply"], readings=self.setup["readings"],
                      conflicts=self.setup["conflicts"], complete=self.setup["supply_complete"])
        started = self.ledger.begin_run(supply, tower, run_id=self.runtime.session.run_id)
        joint = getattr(self.runtime, "joint", None)
        if joint is not None:
            joint.begin_inventory(self.ledger.initial_inventory())
        self._publish(started)
        self.records.emit("note_setup_observed", **self.setup,
                            probability_eligible=self.setup["complete"])
        # The first result compares starting supply with inventory after both rewards.
        self._publish(*self.ledger.begin_battle("battle_1", floor=1, floor_complete=True,
            floor_source="new_run_start", opening_included=True, independently_observed=False,
            analysis_eligible=False, probability_eligible=False,
            analysis_exclusion_reason="opening_and_first_battle_not_separable"))
        self.runtime.logger.debug("Initial note supply: %(starting_supply)s", {
            "starting_supply": self.setup["starting_supply"],
        })
        return self.setup

    def opening_inventory_scope(self):
        return self.inventory_read_scope(self.ledger.opening_inventory_scope())

    def accept_bag_setup(self, read, *, stopping):
        # Keep the first core offer's snapshot separate from the opening supply.
        observed, inventory = read.setup, read.inventory
        if stopping or observed is None:
            self.read_unavailable("note_setup_incomplete")
            return None
        attempt = NoteReadAttempt("note_inventory_incomplete", bag_restored=inventory.restored)
        if not inventory.restored:
            self.ledger.inventory.record_attempt(inventory.observation, attempt)
            raise ValueError("背包音符明细未关闭")
        self.ledger.stage_inventory(inventory.observation, opening_page=inventory.page, attempt=attempt)
        self.setup = dict(self.setup or {}, **{key: value for key, value in observed.items()
                                              if key not in {"inventory", "complete"}})
        self.setup["bag_setup_complete"] = observed["complete"]
        self.setup["complete"] = observed["complete"] and self.setup.get("supply_complete", True)
        if not self.setup["complete"]:
            self.read_unavailable("note_setup_incomplete")
        self.records.emit("note_bag_setup_observed", **observed)
        return observed

    def _tracker_floor(self):
        """Read an action's confirmed route position without creating HUD evidence."""
        tracker = self.runtime.tracker
        return tracker.state.floor if tracker is not None and tracker.decision_route_ready else None

    @staticmethod
    def _route_metadata(floor, floor_source):
        return dict(floor=floor, floor_complete=floor is not None, floor_source=floor_source)

    def _battle(self, floor, *, source_basis=None):
        metadata = self._route_metadata(floor, source_basis or "floor_pending_route_confirmation")
        metadata.update(source_basis=source_basis or "natural_reward_result", independently_observed=True)
        operation_id = f"battle_{floor}" if floor is not None else f"battle_unknown_{uuid.uuid4().hex}"
        self._publish(*self.ledger.begin_battle(operation_id, natural=True, **metadata))
        self.in_shop = False
        if floor is not None:
            self.floor = floor

    @property
    def observes_inventory(self):
        return self.observing and self.ledger.started

    @property
    def visible_melodies(self):
        return self.ledger.visible_melodies

    def publish_hud_inventory(self, observation, layout):
        attempt = NoteReadAttempt("note_bar_incomplete")
        if not observation.get("bar_present", False):
            self.ledger.inventory.record_attempt(observation, attempt)
            self.records.emit("note_inventory_skipped", page=layout, reason=observation.get("bar_reason"), floor=None)
            return None
        if layout == "result" and not self.in_shop and self.ledger.opens_battle_on_result(observation):
            # The Tracker still holds the previous floor when the reward appears.
            self._battle(None)
        self.publish_inventory(observation, page=layout, attempt=attempt, **self.ledger.pending_floor(),
                               last_confirmed_floor=self.floor)
        return observation

    def observe_result(self, observation):
        if not self.ledger.started:
            return
        if observation is not None:
            observation = self.publish_hud_inventory(observation, "result")
        self.ledger.record_result(observed=observation is not None)

    def take_result(self):
        return self.ledger.take_result() if self.ledger.started else None

    def needs_decision_inventory(self):
        return self.ledger.started and (not self.ledger.inventory.latest_read.complete or bool(self._unknown_melodies()))

    def defer_decision_inventory(self, kind):
        return self.ledger.defer_decision_inventory(kind)

    def _boundary_read(self, outcome: NoteBoundaryOutcome) -> NoteBoundaryRead | None:
        if isinstance(outcome, ClosedNoteInterval):
            self._publish(outcome)
            return None
        return outcome

    def prepare_menu_boundary(self, kind):
        boundary = self.ledger.prepare_menu_boundary(kind)
        return self._boundary_read(boundary.outcome), boundary.read_menu_inventory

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
            **self._route_metadata(self._tracker_floor(), "confirmed_shop_action_route"),
            note_id=note_id, quantity=quantity, slot=slot))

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
                attempt=NoteReadAttempt("note_purchase_inventory_unconfirmed", observed=False))

    def before_event(self, *, event_id=None, event_choice_record_id=None, choice="", consequence="",
                     effect=None, spends=False, model_event_id=None, option_id=None,
                     floor=None, floor_confirmed=False, floor_candidates=()):
        operation_id = event_id or uuid.uuid4().hex
        self._publish(self.ledger.close_before_event(operation_id))
        if floor_confirmed and floor is not None:
            self.confirm_battle_route(sum(battle_floor <= floor for battle_floor in BATTLE_ROUTE))
        self.in_shop = False
        floor = floor if floor_confirmed else None
        selection = NoteEventChoice(floor_candidates=tuple(floor_candidates), choice=choice, consequence=consequence,
            effect=effect, spends_notes=spends, event_choice_record_id=event_choice_record_id,
            reported_event_id=model_event_id, option_id=option_id)
        self._publish(*self.ledger.begin_event(operation_id, selection,
            floor=floor, floor_complete=floor is not None, floor_source="confirmed_event_action_route",
            independently_observed=True, analysis_eligible=floor is not None,
            probability_eligible=floor is not None,
            analysis_exclusion_reason=None if floor is not None else "source_identity_unconfirmed"))

    def battle_inventory_boundary(self, page):
        return self._boundary_read(self.ledger.battle_inventory_boundary(page))

    def missing_spend_scope(self):
        return self.ledger.missing_spend_scope()

    def accept_boundary_inventory(self, request, read):
        self._accept_inventory_read(read, event_result=request.purpose == "event_reward",
                                    floor=None, floor_complete=False, last_confirmed_floor=self.floor)
        battle = request.purpose == "battle_reward"
        complete = read.complete
        if read.observation is not None:
            if battle:
                complete = self.finish(NATURAL_REWARD_OBSERVATION, reward=True) is not None
            elif request.close_interval:
                closed = self.ledger.close_event_inventory(True)
                self._publish(closed)
                complete = closed is not None
        self.records.bag_read(request.phase, request.operation_id, complete, read.restored, request.page,
                              read.page if battle or read.observation else None)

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
        if self.ledger.started:
            self.ledger.reset_reward()

    def finish(self, reason="boundary", *, final=False, reward=False, unchanged_by_rule=False):
        if not self.ledger.started:
            return None
        closed = self.ledger.finish_pending(reason=reason, final=final, reward=reward,
                                            unchanged_by_rule=unchanged_by_rule)
        self._publish(closed)
        return closed

    @property
    def concertos(self):
        return self.setup.get("concertos") if self.setup else None

    def accept_settlement(self, inventory, actual):
        if inventory is not None:
            inventory = self.publish_hud_inventory(inventory, "settlement")
        actual["score_and_concertos_complete"] = actual["complete"]
        inventory_complete, scope = self.ledger.inventory_scope_status()
        actual["inventory_complete"] = bool(inventory and inventory["complete"] and inventory_complete)
        actual["complete"] = actual["score_and_concertos_complete"] and actual["inventory_complete"]
        self.finish("settlement", final=True)
        self.records.emit("note_settlement_observed", **actual,
            counts=inventory["counts"] if inventory else None,
            scope_melodies=scope if inventory else [])
        return actual
