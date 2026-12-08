"""Connect natural tower screens to the note inventory ledger."""
from copy import deepcopy
import re
import uuid

from .interactor import Interactor

from .note_floor import read_floor_observation
from .note_bag import OPEN_SKILLS, SKILLS_READY, _retain_conflicts, _run, read_full_inventory
from .note_ledger import NoteLedger
from .note_ocr import TOWER_ELEMENTS, locate_inventory_bar, normalize_image, read_inventory, text_rules
from .note_setup_reader import load_rules, read_bag_skill_page, read_setup, read_settlement
from .critic.rules import BATTLE_FLOORS, LAST_FLOOR, ROUTE
from .ui_flow import read_until
from .note_inventory import NoteReadAttempt
from .note_boundary import NoteBoundaryOutcome, NoteBoundaryRead
from .note_interval import ClosedNoteInterval, NoteEventChoice
from .note_ledger import NATURAL_REWARD_OBSERVATION, NoteLedger


class NoteRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.collector = runtime.collector
        self.ledger = None
        self.setup = None
        self.floor = None
        self.mode = "field"
        self.bag_inventory = None
        self.bag_inventory_revision = None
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
        if scope is None:
            scope = self.ledger.spend_scope()
        scope = tuple(dict.fromkeys((*scope, *self._unknown_melodies())))
        if self.ledger.started:
            self.ledger.require_scope(scope)
        return scope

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
    def observing(self):
        return self.collector.enabled and self.runtime.session.run_confirmed
    def observes_model_inventory(self):
        return bool(getattr(self.runtime, "requires_notes", False)) and self.ledger.started

    def _record(self, event, **fields):
        if self.collector.enabled:
            return self.collector.emit(event, **fields)
    @property
    def enabled(self):
        return self.collector.enabled or bool(getattr(self.runtime, "requires_notes", False))

    def _run_id(self):
        run = getattr(self.collector, "run", None) or {}
        return run.get("run_id") or getattr(getattr(self.runtime, "tracker", None), "run_id", None)
    @property
    def observing(self):
        return self.enabled and self.runtime.session.run_confirmed

    def reset(self):
        self.finish("task_restart")
        self.ledger, self.setup, self.floor = None, None, None
        self.mode = "field"
        self.bag_inventory = None
        self.bag_inventory_revision = None


    def _emit(self, rows):
        if not rows or not self.collector.enabled:
            return
        if isinstance(rows, dict):
            rows = [rows]
        for row in rows:
            row = dict(row)
            event = row.pop("event_type")
            if event in {"note_delta", "note_inventory_observed"}:
                row["probability_eligible"] = (bool(row.get("complete", False)) and row.get("floor") is not None
                    and row.get("floor_complete", True) and row.get("independently_observed", True)
                    and row.get("analysis_eligible", True))
            self.collector.emit(event, **row)
            if event == "note_delta":
                self.runtime.logger.debug("Note delta: source=%(source)s floor=%(floor)s total=%(total)s status=%(status)s", {
                    "source": row["source_type"], "floor": row.get("floor", "?"),
                    "total": row.get("total"), "status": row.get("status"),
                })

    def _tower(self, context):
        node = context.get_node_data("星塔_属性塔选择_agent") or {}
        elements = tuple(node.get("attach", {}).get("active_melodies", ()))
        return next(name for name, pair in TOWER_ELEMENTS.items() if set(pair) == set(elements))

    def _image(self, image):
        return image if image.shape[:2] == (720, 1280) else normalize_image(image)

    def read_start_setup(self, context, image, node, box):
        """Read supply while the recognized start button still holds this page."""
        image = self._image(image)
        observed, first = None, True
        current_box = list(box)

        def observe(frame):
            nonlocal image, observed, first, current_box
            if not first:
                button = context.run_recognition(node, frame)
                current_box = list(button.best_result.box) if button and button.hit else None
                if current_box is None:
                    return None
            first = False
            image = self._image(frame)
            current = read_setup(context, image, read_discs=False)
            if observed and observed["conflicts"]:
                supply = _retain_conflicts(
                    dict(counts=observed["starting_supply"], readings=observed["readings"],
                         conflicts=observed["conflicts"]),
                    dict(counts=current["starting_supply"], readings=current["readings"],
                         conflicts=current["conflicts"], complete=current["supply_complete"]))
                current.update(starting_supply=supply["counts"], readings=supply["readings"],
                               conflicts=supply["conflicts"], supply_complete=False, complete=False)
                current["raw"] = dict(current.get("raw", {}), starting_supply=current["readings"])
            observed = current
            return observed if observed["supply_complete"] else None

        read_until(context, observe, initial_image=image)
        return image, observed, current_box

    def start(self, context, image, *, setup):
        if not self.observing or setup is None:
            return None
        self.ledger = NoteLedger()
        self.mode, self.floor = "field", 1
        image = self._image(image)
        self.bag_inventory = None
        self.bag_inventory_revision = None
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
    def accept_start_setup(self, setup):
        self.ledger.inventory.record_attempt(dict(complete=setup["supply_complete"]),
                                             NoteReadAttempt("starting_supply_incomplete"))

    def start(self, tower, *, setup):
        self.in_shop, self.floor = False, 1
        self.setup = setup
        supply = dict(counts=self.setup["starting_supply"], readings=self.setup["readings"],
                      conflicts=self.setup["conflicts"], complete=self.setup["supply_complete"])
        self._emit(self.ledger.begin_run(supply, self._tower(context),
            run_id=self._run_id(),
            main_discs=self.setup["main_discs"], setup_complete=self.setup["complete"]))
        self._record("note_setup_observed", **self.setup,
        started = self.ledger.begin_run(supply, tower, run_id=self.runtime.session.run_id)
        joint = getattr(self.runtime, "joint", None)
        if joint is not None:
            joint.begin_inventory(self.ledger.initial_inventory())
                            probability_eligible=self.setup["complete"])
        # The first result compares starting supply with inventory after both rewards.
        self._emit(self.ledger.begin_battle("battle_1", floor=1, floor_complete=True,
            floor_source="new_run_start", opening_included=True, independently_observed=False,
            analysis_eligible=False, probability_eligible=False,
            analysis_exclusion_reason="opening_and_first_battle_not_separable"))
        self.runtime.logger.debug("Initial note supply: %(starting_supply)s", {
            "starting_supply": self.setup["starting_supply"],
        })
        return self.setup

    def read_bag_setup(self, context):
        """Read an already open bag; leave closing it to the caller.
    def opening_inventory_scope(self):
        return self.inventory_read_scope(self.ledger.opening_inventory_scope())

        The first core offer precedes the first note-result animation. This
        snapshot may inform the model, but must not replace the frozen supply
        baseline or advance the pending battle's accounting revision.
        """
        if not self.observing or self.ledger is None:
            return None
        if not _run(context, OPEN_SKILLS):
            raise ValueError("背包秘纹技能页未打开")
        image = self._image(Interactor.capture(context))
        observed = bar_inventory = None
        first = True

        def observe(frame):
            nonlocal image, observed, bar_inventory, first
            if not first:
                ready = context.run_recognition(SKILLS_READY, frame)
                if not ready or not ready.hit:
                    return None
            first = False
            image = self._image(frame)
            observed = read_bag_skill_page(context, image)
            bar_inventory = _retain_conflicts(bar_inventory,
                read_inventory(context, image, "bag", tower=self._tower(context)))
            if observed["complete"] and bar_inventory["complete"]:
                return True

        read_until(context, observe, initial_image=image)
        if context.tasker.stopping or observed is None:
    def accept_bag_setup(self, read, *, stopping):
        # Keep the first core offer's snapshot separate from the opening supply.
        observed, inventory = read.setup, read.inventory
        if stopping or observed is None:
            self.read_unavailable("note_setup_incomplete")
            return None
        requirements = observed.pop("requirement_readings")
        # The first battle adds tower drops only. A confirmed off-tower supply
        # remains valid; it is not an extra row that must be found in the bag.
        scope = (*self.ledger.visible_melodies, *self.ledger.unresolved_spend_extras())
        inventory, restored = read_full_inventory(context, scope,
            bag_open=True, close_bag=False, requirement_readings=requirements,
            bar_observation=bar_inventory, reread_skill_page=False)
        if not restored:
        attempt = NoteReadAttempt("note_inventory_incomplete", bag_restored=inventory.restored)
        if not inventory.restored:
            self.ledger.inventory.record_attempt(inventory.observation, attempt)
            raise ValueError("背包音符明细未关闭")
        observed["inventory"] = inventory
        observed["inventory_complete"] = bool(inventory and inventory["complete"])
        if inventory is not None:
            self.ledger.cache_spend_extras(inventory, page=self._bag_page(inventory))
        self.bag_inventory = inventory
        self.bag_inventory_revision = self.ledger.revision
        self.ledger.stage_inventory(inventory.observation, opening_page=inventory.page, attempt=attempt)
        self.setup = dict(self.setup or {}, **{key: value for key, value in observed.items()
                                              if key not in {"inventory", "complete"}})
        self.setup["bag_setup_complete"] = observed["complete"]
        self.setup["complete"] = observed["complete"] and self.setup.get("supply_complete", True)
        self._record("note_bag_setup_observed", **observed)
        if not self.setup["complete"]:
            self.read_unavailable("note_setup_incomplete")
        return observed

    def _expected_floors(self, page):
        """Use the shared tower route as a prior, never as an OCR replacement."""
        expected = []
        tracker = self.runtime.tracker
        floor = (self.runtime.session.last_confirmed_floor or {}).get("floor")
        hint = tracker.state.floor if tracker is not None else None
        if hint and 1 <= hint <= LAST_FLOOR and (floor is None or hint >= floor):
            expected.append(hint)
        if page in {"field", "result"} and tracker is not None and tracker.pending_event is not None:
            expected.extend(tracker.event_location()["floor_candidates"])
        if floor is not None:
            next_battle = next((value for kind, value, _ in ROUTE
                                if kind == "BATTLE" and value > floor), None)
            expected.append(floor)
            if page == "event":
                next_event = next((value for kind, value, _ in ROUTE
                                   if kind == "EVENT" and value > floor), None)
                if next_event:
                    expected.append(next_event)
            # Shop entry/exit updates this UI mode even when recording is off.
            elif self.mode != "shop" and next_battle:
                expected.append(next_battle)
        return tuple(dict.fromkeys(expected))

    def _floor_observation(self, context, image, page, provided=None):
        expected = self._expected_floors(page)
        if provided is not None:
            observation = dict(floor=provided, complete=True, source="provided_context", raw=[])
        elif page == "potential":
            # Potential selection blurs the scene, including the floor plaque.
            # Read it from the clear reward screen before attributing its stock.
            observation = dict(floor=None, observed_floor=None, observed_floors=[],
                complete=False, source="floor_hud", reason="floor_hud_obscured",
                alternative="result_floor_hud", raw=[], conflicts=[])
        elif page in {"event", "settlement"}:
            # These full-screen pages replace the floor plaque. The same
            # coordinates can contain a concerto requirement such as 15/15.
            # Read the floor when the operation's result exposes it again.
            observation = dict(floor=None, observed_floor=None, observed_floors=[],
                complete=False, source="floor_hud", reason="floor_hud_not_displayed",
                raw=[], conflicts=[])
        else:
            observation = read_floor_observation(context, image, expected_floors=expected)
        observation.setdefault("expected_floors", list(expected))
        observation.setdefault("sequence_consistent",
            observation["floor"] in expected if observation["floor"] is not None and expected else None)
        return observation

    def _read_floor(self, context, image, page, provided=None, *, observation=None):
        if observation is None:
            observation = self._floor_observation(context, image, page, provided)
        current = self.runtime.session.observe_floor(page, observation)
        floor_id = self._record("note_floor_observed", page=page, **observation)
        if floor_id:
            # emit may return an earlier row for an identical observation.
            current["floor_observation_id"] = floor_id
            observation = dict(observation, floor_observation_id=floor_id)
        return observation

                self._record("note_source_floor_confirmed",
                    operation_id=pending["operation_id"], source_type="battle", **metadata)
        if floor is not None:
            self.floor = floor

    def capture(self, context, image, layout="result", floor=None, observation=None, *, continue_box=None):
        """Read the route HUD and requested notes; rereads refresh the click box."""
        if not self.runtime.session.run_confirmed:
            return None, True, False
        collect_notes = self.observing and self.ledger is not None
        image = self._image(image)
        supplied = observation is not None
        read_page = read_inventory if collect_notes else locate_inventory_bar
        observation = observation or read_page(context, image, layout)
        floor_observation = (self._floor_observation(context, image, layout, floor)
                             if observation.get("bar_present") else None)
        anchors = {"result": "星塔_点击空白处关闭_agent", "event": "星塔_节点_进入对话选择_agent"}
        needs_floor = layout == "result" and floor is None
        if (observation.get("bar_present") and layout in anchors
                and ((collect_notes and not supplied and not observation["complete"])
                     or (needs_floor and not floor_observation["complete"]))):
            if continue_box is not None:
                continue_box.clear()

            def observe(frame):
                nonlocal image, observation, floor_observation
                anchor = context.run_recognition(anchors[layout], frame)
                if continue_box is not None:
                    continue_box[:] = anchor.best_result.box if anchor and anchor.hit else ()
                if not anchor or not anchor.hit:
                    return None
                image = self._image(frame)
                current = read_page(context, image, layout)
                observation = _retain_conflicts(observation, current) if collect_notes else current
                floor_observation = (self._floor_observation(context, image, layout, floor)
                                     if observation.get("bar_present") else None)
                if (observation.get("bar_present") and (not collect_notes or observation["complete"])
                        and (not needs_floor or (floor_observation and floor_observation["complete"]))):
                    return True

            read_until(context, observe)
        if context.tasker.stopping:
            return None, True, False
        restored = continue_box is None or bool(continue_box)
    def publish_hud_inventory(self, observation, layout):
        attempt = NoteReadAttempt("note_bar_incomplete")
        if not observation.get("bar_present", False):
            self.runtime.session.observe_floor(layout, dict(floor=None, complete=False,
                source="floor_hud", reason=observation.get("bar_reason")))
            if collect_notes:
                self._record("note_inventory_skipped", page=layout,
                    reason=observation.get("bar_reason"), floor=None)
            return None, restored, False
        floor_observation = self._read_floor(context, image, layout, floor, observation=floor_observation)
        if not collect_notes:
            return None, restored, False
        floor = floor_observation["floor"]
        pending = self.ledger.pending
        if layout == "event":
            if floor is not None:
                self.floor = floor
        elif pending and pending["source_type"] == "event" and layout == "result":
            candidates = pending["metadata"].get("event_floor_candidates", [])
            if floor is not None and (floor == self.floor or floor in candidates):
                self.floor = floor
                self.ledger.update_pending_metadata(stable_event_result_confirmed=True,
                    floor=floor, floor_complete=True, floor_source="stable_event_reward_page",
                    floor_observation=floor_observation, independently_observed=True,
                    analysis_eligible=True, analysis_exclusion_reason=None)
            elif (floor is not None and (self.floor is None or floor > self.floor)
                    and floor in BATTLE_FLOORS):
                self._battle(floor, floor_observation)
            else:
                self.ledger.update_pending_metadata(independently_observed=False,
                    analysis_eligible=False, probability_eligible=False,
                    analysis_exclusion_reason="source_identity_unconfirmed")
        elif pending and pending["source_type"] == "combined_interval":
            if (floor is not None and (self.floor is None or floor > self.floor)
                    and not any(source["source_type"] == "battle" for source in pending["mixed_sources"])
                    and floor in BATTLE_FLOORS):
                self._battle(floor, floor_observation)
            if floor is not None:
                self.floor = floor
        elif self.mode == "combined_complete" and self.floor is None:
            self.floor = floor
        elif floor is not None and (floor != self.floor or (pending is None and self.mode not in {
                "shop", "event_complete", "combined_complete"})):
            self._battle(floor, floor_observation)
        elif floor is None and pending is None and layout == "result" and self.mode != "combined_complete":
            self._battle(None, floor_observation)
        row = self.ledger.observe(observation, page=layout)
        row.update(floor=floor, floor_complete=floor_observation["complete"],
            floor_observation=floor_observation, last_confirmed_floor=self.floor)
        self._emit(row)
        pending = self.ledger.pending
        if restored and layout == "result" and pending and pending["source_type"] in {"event", "combined_interval"}:
            restored, navigated = self.complete_event_inventory(context, page="stable_battle_reward",
                close_interval=(pending["source_type"] == "combined_interval"
                                or pending["metadata"].get("stable_event_result_confirmed", False)))
            return observation, restored, navigated
        return observation, restored, False

        floor_observation = self._read_floor(context, self._image(image), "potential")
        floor = floor_observation["floor"]
                page_id = self._record("note_stable_page_observed", page="potential",
                    source_basis="main_pipeline_confirmed_potential_page")
            page_id = self._record("note_stable_page_observed", page="potential",
                source_basis="main_pipeline_confirmed_potential_page")

    def observe_event(self, context, image):
        """Read the already visible event inventory before the model scores it."""
        if not self.observing:
            return
        self.capture(context, image, "event")
            self.ledger.inventory.record_attempt(observation, attempt)
            return None
        if layout == "result" and not self.in_shop and self.ledger.opens_battle_on_result(observation):
            # The Tracker still holds the previous floor when the reward appears.
            self._battle(None)
        return observation

    def observe_result(self, observation):
        if not self.ledger.started:
            return
                floor_observation = self.runtime.session.current_floor_observation or {}
                candidates = self._event_floor_candidates()
                preceding = self.runtime.session.last_confirmed_floor or {}
                if (not floor_observation.get("complete") and len(candidates) == 1
                        and preceding.get("floor") in candidates):
                    floor_observation = dict(preceding, source="previous_clear_floor_hud")
                metadata = dict(
                    floor=floor_observation.get("floor"),
                    floor_complete=bool(floor_observation.get("complete")),
                    floor_source=floor_observation.get("source"), floor_observation=floor_observation,
                    independently_observed=True, analysis_eligible=bool(floor_observation.get("complete")),
                    probability_eligible=bool(floor_observation.get("complete")),
                    analysis_exclusion_reason=None if floor_observation.get("complete") else "source_identity_unconfirmed",
                    event_floor_candidates=candidates, **selection)
        if observation is not None:
            observation = self.publish_hud_inventory(observation, "result")
        self.ledger.record_result(observed=observation is not None)

    def _event_floor_candidates(self):
        """Limit a hidden event to the route segment before the next battle."""
        if self.floor is None:
            return []
        next_battle = next((floor for kind, floor, _ in ROUTE
                            if kind == "BATTLE" and floor > self.floor), LAST_FLOOR + 1)
        return sorted({floor for kind, floor, _ in ROUTE
                       if kind in {"EVENT", "EXTRA"} and self.floor <= floor < next_battle})
    def take_result(self):
        return self.ledger.take_result() if self.ledger.started else None

    @staticmethod
    def _bag_page(observation):
        return "bag_skill" if observation.get("layout") == "bag_skill" else "bag_detail"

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
    def observe_natural_battle(self, battle_count, *, floor, source_basis):
        """Use the route position only for the battle at that position."""
        accounted = self.ledger.closed_battle_count + self.ledger.pending_battle_count()
        if battle_count == accounted + 1:
            self._battle(floor, source_basis=source_basis)
        elif battle_count == accounted and self.ledger.locate_pending_battle(floor, source_basis):
            self.floor = floor
        return battle_count == self.ledger.closed_battle_count + 1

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
        self._record("note_bag_inventory_read", phase=phase, operation_id=pending["operation_id"],
            complete=bool(observation and observation["complete"]), bag_closed=restored, page=page,
            inventory_page=self._bag_page(observation) if observation else None)
        return observation, restored, True


    def complete_potential_reward_inventory(self, screen, *, source_event_id):
        """Complete this event's pending notes; re-locate controls only after navigation."""
        pending = self.ledger.pending if self.ledger is not None else None
        if (source_event_id is None or not pending or pending["source_type"] != "event"
                or source_event_id != pending["operation_id"]):
            return True, False
        restored, navigated = self.complete_event_inventory(screen.context, page="stable_event_potential")
        if restored and navigated:
            screen.screenshot()
            result = screen.context.run_recognition("星塔_节点_进入潜能选择_agent", screen.image)
            restored = bool(result and result.hit)
        return restored, navigated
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
        complete = (read.observation is not None and self.finish(NATURAL_REWARD_OBSERVATION, reward=True) is not None
                    if battle else read.complete)
        if not battle:
            self._publish(self.ledger.close_event_inventory(request.close_interval and read.complete))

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
        self.mode = "shop"

    def after_shop(self):
        self.finish("shop_exit")
        self.mode = "field"

    def finish(self, reason="boundary"):
        if self.ledger is not None:
            self._emit(self.ledger.finish_pending(reason=reason))

    def settlement(self, context, image):
        if not self.observing or self.ledger is None:
            return None
        image = self._image(image)
        # A missed tab switch leaves the potential list at these same ROIs.
        # Without the skill-page inventory, those words/digits are not results.
        order = self.setup.get("concertos") if self.setup else None
        inventory = None
        actual = None
        first = True

        def observe(frame):
            nonlocal image, inventory, actual, first
            if not first:
                ready = context.run_recognition("星塔_记录界面_读取数值_agent", frame)
                if not ready or not ready.hit:
                    return None
            image = self._image(frame)
            current = read_inventory(context, image, "settlement")
            first = False
            inventory = _retain_conflicts(inventory, current)
            actual = (read_settlement(context, image, order) if inventory.get("bar_present") else
                dict(actual_concertos=[], score=None, score_raw=[], complete=False,
                     reason="settlement_page_not_confirmed"))
            if inventory["complete"] and actual["complete"]:
                return True

        read_until(context, observe, initial_image=image)
        if context.tasker.stopping or actual is None:
    def finish(self, reason="boundary", *, final=False, reward=False, unchanged_by_rule=False):
        if not self.ledger.started:
            return None
        inventory, _, _ = self.capture(context, image, "settlement", observation=inventory)
        closed = self.ledger.finish_pending(reason=reason, final=final, reward=reward,
                                            unchanged_by_rule=unchanged_by_rule)
        self._publish(closed)
        return closed
        actual["score_and_concertos_complete"] = actual["complete"]
        actual["inventory_complete"] = bool(inventory and inventory["complete"] and self.ledger
                                             and self.ledger.current_observation["complete"])
        actual["complete"] = actual["score_and_concertos_complete"] and actual["inventory_complete"]
        self.finish("settlement")
        self._record("note_settlement_observed", **actual,
            counts=inventory["counts"] if inventory else None,
            scope_melodies=self.ledger.current_observation["scope_melodies"] if inventory else [])
        return actual

    def derived_concertos(self):
        inventory = self.current_inventory()
        if not self.setup or inventory is None:
            return []
        counts = dict(inventory["counts"])
        unread = set(inventory.get("missing", ())) | set(inventory.get("incomplete", ())) | set(inventory.get("conflicts", ()))
        carried = {key: value for key, value in self.ledger.known_spend_extras().items()
                   if counts.get(key) is None and key not in unread}
        counts.update(carried)
        groups = load_rules()["concerto_groups"]
        cards = self.setup.get("concertos")
        if cards is None:
            cards = [dict(slot=slot, group_id=group, disc_slot=disc["slot"], mapping_status="catalogue")
                     for slot, (disc, group) in enumerate(
                         ((disc, group) for disc in self.setup["main_discs"]
                          for group in disc["secondary_group_ids"]), 1)]
        rows = []
        for card in cards:
            group = card.get("group_id")
            if group is None:
                continue
            levels = groups[str(group)]
            complete = bool(levels) and all(counts.get(key) is not None
                for entry in levels for key in entry["need"])
            level = max((entry["level"] for entry in levels
                         if complete and all(counts[key] >= need
                                             for key, need in entry["need"].items())), default=0)
            row = dict(slot=card["slot"], group_id=group, disc_slot=card.get("disc_slot"),
                mapping_status=card.get("mapping_status", "position"), level=level if complete else None,
                source="inventory_and_local_rules", basis="local_rules_derivation",
                complete=complete)
            used = sorted({key for entry in levels for key in entry["need"] if key in carried})
            if used:
                row["carried_melodies"] = used
            rows.append(row)
        return rows
