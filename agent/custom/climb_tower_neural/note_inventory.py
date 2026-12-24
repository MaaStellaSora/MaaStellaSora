"""Inventory observations, tower scopes and carried off-tower readings."""
from copy import deepcopy
from dataclasses import dataclass

from .note_catalog import MELODIES, TOWER_ELEMENTS, note_ids, visible_melodies_for_tower


def unresolved_melodies(observation):
    """Names explicitly unread or conflicting, independent of the caller's scope."""
    return (set(observation.get("missing", ())) | set(observation.get("incomplete", ()))
            | set(observation.get("conflicts", ())))


def complete_in_scope(snapshot, scope):
    """An extra note's unknown stock does not invalidate another page scope."""
    unresolved = unresolved_melodies(snapshot)
    if any(snapshot["counts"][melody] is None for melody in scope) or unresolved.intersection(scope):
        return False
    if snapshot["complete"]:
        return True
    observation = snapshot.get("observation") or snapshot
    return bool(unresolved.difference(scope)) and not (
        observation.get("stopped") or observation.get("unresolved_regions"))


def inventory_difference(before, after):
    return {melody: after[melody] - before[melody]
            if before[melody] is not None and after[melody] is not None else None
            for melody in MELODIES}


def _unknown_counts():
    return dict.fromkeys(MELODIES)


@dataclass(frozen=True)
class InventoryReading:
    observation: dict
    inventory_revision: int


@dataclass(frozen=True)
class NoteReadEvidence:
    """The latest attempt, its failure if incomplete, and the exact inventory reading it accepted."""

    failure: str = "notes_not_observed"
    observation: dict | None = None
    inventory: InventoryReading | None = None

    @property
    def complete(self):
        return bool(self.observation and self.observation.get("complete"))

    def directly_observed_counts(self):
        observed = self.observation or {}
        unread = unresolved_melodies(observed)
        return {key: value for key, value in observed.get("counts", {}).items() if value is not None and key not in unread}


@dataclass(frozen=True)
class InitialNoteInventory:
    tower: str
    counts: dict[str, int | None]
    complete: bool


class NoteInventory:
    def __init__(self):
        self.latest_read = NoteReadEvidence()
        self.tower = None
        self.active_melodies = ()
        self.visible_melodies = ()
        self.tracked_melodies = ()
        self.supply = None
        self.initial = _unknown_counts()
        self._initial_complete = False
        self.initial_sources = dict.fromkeys(MELODIES, "unknown")
        self.last_displayed_counts = _unknown_counts()
        self._current_snapshot = self.unknown_snapshot()
        self._spend_extras = {}
        self._possible_spend_extras = set()
        self._staged_read = None

    @property
    def snapshot(self):
        return self._current_snapshot

    @property
    def revision(self):
        return self._current_snapshot["revision"] or 0

    def initial_inventory(self):
        return InitialNoteInventory(self.tower, dict(self.initial), self._initial_complete)

    def record_attempt(self, observation, failure, *, inventory=None):
        self.latest_read = NoteReadEvidence(failure, observation, inventory)

    def stage_read(self, observation, *, opening_page=None, failure=None):
        """Keep a bag read beside the current snapshot, without advancing the accounting baseline."""
        if opening_page is not None:
            self.cache_spend_extras(observation, page=opening_page)
        self._staged_read = (InventoryReading(deepcopy(observation), self.revision)
                             if observation is not None else None)
        if failure is not None:
            self.record_attempt(self._staged_read.observation if self._staged_read else None, failure,
                                inventory=self._staged_read)

    def decision_observation(self):
        """The opening bag read until the first inventory page replaces it."""
        if self._staged_read is not None and self._staged_read.inventory_revision == self.revision:
            return self._staged_read.observation
        return self._current_snapshot

    def _counts_with_persistent_evidence(self, observation):
        values = dict(observation.get("counts", {}))
        unread = unresolved_melodies(observation)
        for melody, count in self.known_spend_extras().items():
            if values.get(melody) is None and melody not in unread:
                values[melody] = count
        if isinstance(self.supply, dict) and self.supply.get("complete", False):
            # Exhaustive supply establishes zero for absent off-tower types.
            for melody in MELODIES:
                if values.get(melody) is None and melody not in self.visible_melodies and not self.initial.get(melody):
                    values[melody] = 0
        return values

    def purchase_counts(self):
        """Use the current or same-revision staged read plus proved off-tower stock."""
        if not self.latest_read.complete:
            return self.latest_read.directly_observed_counts()
        counts = self._counts_for_latest_read()
        return {melody: counts.get(melody) for melody in note_ids()}

    def _counts_for_latest_read(self):
        reading = self.latest_read.inventory
        if reading is None or reading.inventory_revision != self.revision:
            return {}
        return self._counts_with_persistent_evidence(reading.observation)

    def purchase_result_count(self, melody, operation_id, *, after_revision):
        snapshot = self.snapshot
        if (self.revision > after_revision and snapshot.get("purchase_operation") == operation_id
                and melody in snapshot["scope_melodies"] and melody not in unresolved_melodies(snapshot)):
            return snapshot["counts"][melody]
        return None

    def decision_counts(self, *, carry_last_displayed=False):
        """Use confirmed off-tower facts and, for scoring only, the previous display."""
        values = self._counts_with_persistent_evidence(self.decision_observation())
        if carry_last_displayed:
            for melody, value in self.last_displayed_counts.items():
                if values.get(melody) is None and value is not None:
                    values[melody] = value
        return values

    def opening_result_matches_staged_read(self):
        # Opening detail may confirm the result even after its revision advances.
        if self._staged_read is None or not self._staged_read.observation.get("complete"):
            return False
        bag = self._staged_read.observation["counts"]
        return all(bag.get(key) is not None and bag[key] == self.snapshot["counts"][key]
                   for key in self.visible_melodies)

    def with_unchanged_extras(self, unchanged):
        """Complete only omitted fields, leaving the actual observation untouched."""
        after = self.snapshot
        carried = {key: value for key, value in unchanged.items()
                   if key not in after["scope_melodies"] and after["counts"][key] is None}
        if carried:
            after = dict(after, counts={**after["counts"], **carried},
                         scope_melodies=[*after["scope_melodies"], *carried])
        return after, carried

    def inventory_scope(self, displayed=()):
        """The tower's nine types, held extras and additional displayed types."""
        return tuple(dict.fromkeys((*self.visible_melodies,
            *(key for key, value in self.last_displayed_counts.items() if value is not None and value > 0),
            *displayed)))

    def cache_spend_extras(self, observation, *, page):
        """Remember actual off-tower reads without advancing an inventory frame.

        Ordinary gains cannot add off-tower notes. These component readings
        stay usable until a real random-spend click invalidates them. An
        absent component is untouched; an explicitly failed read is unknown.
        """
        if observation is None:
            return
        raw = observation
        counts = raw["counts"]
        readings = [row for row in raw.get("readings", ()) if row.get("kind") != "skipped"]
        unresolved = unresolved_melodies(raw)
        attempted = {key for key, value in counts.items() if value is not None}
        attempted.update(row.get("melody") for row in readings)
        attempted.update(unresolved)
        extras = [key for key in MELODIES if key not in self.visible_melodies and key in attempted]
        self._track(extras)
        for melody in extras:
            count = None if melody in unresolved else counts.get(melody)
            self._spend_extras[melody] = dict(count=count, valid=count is not None,
                page=page or "inventory", revision=self.revision, source=raw.get("sources", {}).get(melody, "inventory"),
                readings=deepcopy([row for row in readings if row.get("melody") == melody]))
            if count == 0:
                self._possible_spend_extras.discard(melody)
            else:
                self._possible_spend_extras.add(melody)

    def known_spend_extras(self):
        """Return only explicitly read off-tower counts that remain valid."""
        return {key: row["count"] for key, row in self._spend_extras.items() if row["valid"]}

    def invalidate_spend_extras(self):
        for melody in self._possible_spend_extras:
            if melody in self._spend_extras:
                self._spend_extras[melody]["valid"] = False

    def possible_spend_extras(self):
        return set(self._possible_spend_extras)

    def known_spend_observation(self, melody):
        return self._spend_extras.get(melody)

    def unresolved_spend_extras(self):
        """Off-tower stock that a spend needs but no trustworthy read supplies."""
        known = self.known_spend_extras()
        return tuple(key for key in MELODIES if key in self._possible_spend_extras and key not in known)

    def _track(self, melodies):
        self.tracked_melodies += tuple(key for key in MELODIES
                                      if key in melodies and key not in self.tracked_melodies)

    def unknown_snapshot(self):
        return dict(counts=_unknown_counts(), sources=dict.fromkeys(MELODIES, "unknown"),
                    scope_melodies=list(self.visible_melodies),
                    complete=False, missing=list(self.tracked_melodies), incomplete=[],
                    conflicts=[], page=None, revision=None)

    def _snapshot(self, observation, page, revision):
        raw = observation
        counts = _unknown_counts()
        counts.update({key: value for key, value in
                       raw["counts"].items()
                       if key in counts})
        observed = {key for key, value in counts.items() if value is not None}
        observed.update(item["melody"] for item in raw.get("readings", ())
                        if item.get("kind") != "skipped" and item.get("melody") in MELODIES)
        observed.update(raw.get("conflicts", ()))
        observed.update(raw.get("incomplete", ()))
        self._track(observed)
        # In-run bars always show the tower's nine types, regardless of the
        # party or extra elements supplied by discs. OCR does not choose this
        # scope. Settlement appends held extras, but omits unheld extras even
        # if a requirement previously displayed their explicit zero count.
        scope = (self.visible_melodies if page in ("event", "result") else
                 self.inventory_scope(raw.get("scope_melodies", ())) if page == "settlement" else
                 tuple(raw.get("scope_melodies", self.tracked_melodies)))
        conflicts = list(raw.get("conflicts", ()))
        for melody in conflicts:
            if melody in counts:
                counts[melody] = None
        missing = [melody for melody in scope if counts[melody] is None]
        incomplete = list(raw.get("incomplete", ()))
        complete = bool(self.visible_melodies) and not (missing or conflicts or incomplete)
        complete = complete and raw.get("complete", True)
        for melody in scope:
            if counts[melody] is not None:
                self.last_displayed_counts[melody] = counts[melody]
        return dict(counts=counts,
                    sources={key: "inventory" if value is not None else "unknown"
                             for key, value in counts.items()},
                    scope_melodies=list(scope),
                    complete=bool(complete), missing=missing, incomplete=incomplete,
                    conflicts=conflicts, page=page, revision=revision, observation=deepcopy(observation))

    def begin(self, supply, tower):
        """Initialize a new run from the right-hand supply total exactly once.

        Supply is the ``counts/readings`` observation from the setup reader.
        An actually observed empty list means all nine selected-tower counts
        start at rule-derived zero.
        Explicitly unread listed entries stay unknown. An incomplete reading
        with no supply values leaves the entire initial baseline unknown.
        """
        self.tower = tower
        self.active_melodies = TOWER_ELEMENTS[tower]
        self.visible_melodies = visible_melodies_for_tower(tower)
        self._track(self.visible_melodies)
        self.supply = deepcopy(supply)
        entries = [item for item in supply.get("readings", ()) if item.get("kind") != "skipped"]
        values = supply["counts"]
        if "readings" in supply:
            values = {item["melody"]: values.get(item["melody"])
                      for item in entries if item.get("melody") in MELODIES}
        conflicts = list(supply.get("conflicts", ()))
        if conflicts:
            values = dict(values)
        for melody in conflicts:
            if melody in MELODIES:
                values[melody] = None
        self._track(values)
        supply_missing = not supply.get("complete", True) and not values
        for melody in self.tracked_melodies:
            if melody in values:
                self.initial[melody] = values[melody]
                self.initial_sources[melody] = ("supply_total_ocr" if values[melody] is not None
                                                else "unknown")
            elif not supply_missing:
                self.initial[melody] = 0
                self.initial_sources[melody] = "initial_rule"
        missing = [melody for melody in self.tracked_melodies if self.initial[melody] is None]
        complete = not missing and supply.get("complete", True)
        self._initial_complete = bool(complete)
        self.last_displayed_counts = deepcopy(self.initial)
        self._current_snapshot = dict(counts=deepcopy(self.initial), sources=deepcopy(self.initial_sources),
                                      scope_melodies=list(self.tracked_melodies),
                                      complete=bool(complete), missing=missing, incomplete=[], conflicts=conflicts,
                                      page="initial_supply", revision=0)
        self.record_attempt(dict(complete=supply.get("complete", True)), "starting_supply_incomplete",
                            inventory=InventoryReading(self._current_snapshot, self.revision))
        if not complete:
            self._possible_spend_extras.update(key for key in MELODIES if key not in self.visible_melodies)
        self.cache_spend_extras(dict(counts=values, sources=self.initial_sources,
            readings=entries,
            missing=[key for key, value in values.items() if value is None], conflicts=conflicts),
            page="initial_supply")

    def observe(self, observation, page, *, purchase_operation=None, failure=None):
        snapshot = self._snapshot(observation, page, self.revision + 1)
        if purchase_operation is not None:
            snapshot["purchase_operation"] = purchase_operation
        self._current_snapshot = snapshot
        self.cache_spend_extras(observation, page=snapshot["page"])
        if failure is not None:
            self.record_attempt(snapshot["observation"], failure, inventory=InventoryReading(snapshot, self.revision))
        return snapshot
