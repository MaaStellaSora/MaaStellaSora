@dataclass(frozen=True)
class NoteReadAttempt:
    reason: str
    bag_restored: bool | None = None
    observed: bool = True


@dataclass(frozen=True)
class InventoryReading:
    observation: dict
    inventory_revision: int


@dataclass(frozen=True)
class NoteReadEvidence:
    """The latest attempt and the exact inventory reading it accepted."""

    read_revision: int = 0
    attempt: NoteReadAttempt = NoteReadAttempt("notes_not_observed")
    observation: dict | None = None
    inventory: InventoryReading | None = None

    @property
    def complete(self):
        return bool(self.observation and self.observation.get("complete"))

    def directly_observed_counts(self):
        observed = self.observation or {}
        unread = unresolved_melodies(observed)
        return {key: value for key, value in observed.get("counts", {}).items() if value is not None and key not in unread}

    def record(self):
        status = dict(complete=self.complete, reason=None if self.complete else self.attempt.reason,
                      revision=self.read_revision)
        if not self.complete and self.observation:
            status["observed_counts"] = self.directly_observed_counts()
        if self.attempt.bag_restored is not None:
            status.update(bag_attempted=True, page_restored=self.attempt.bag_restored)
        return status
        self.latest_read = NoteReadEvidence() if latest_read is None else latest_read
        self._staged_read = None
    def initial_inventory(self):
        return InitialNoteInventory(self.tower, dict(self.initial), self._initial_complete)

    def record_attempt(self, observation, attempt, *, inventory=None):
        self.latest_read = NoteReadEvidence(self.latest_read.read_revision + 1, attempt, observation, inventory)

    def stage_read(self, observation, *, attempt=None):
        self._staged_read = (InventoryReading(deepcopy(observation), self.revision)
                             if observation is not None else None)
        if attempt is not None:
            self.record_attempt(self._staged_read.observation if self._staged_read else None, attempt,
                                inventory=self._staged_read)
    def decision_observation(self):
        return deepcopy(self._active_read())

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
        values = self._counts_with_persistent_evidence(self._active_read())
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

    def opening_result_with_supply(self, before_counts, scope):
        """Carry omitted types only. A displayed or conflicting read owns its value."""
        after = self.snapshot
        carried = {key: count for key, count in self.known_spend_extras().items()
                   if key in scope and key not in after["scope_melodies"]
                   and after["counts"][key] is None and before_counts[key] == count}
        if carried:
            after = dict(after, counts={**after["counts"], **carried},
                         scope_melodies=[*after["scope_melodies"], *carried])
        return after, carried
        self._initial_complete = bool(complete)
        if self.latest_read.complete:
            self.latest_read = replace(self.latest_read, inventory=InventoryReading(self._current_snapshot, self.revision))
    def observe(self, observation, page, *, purchase_operation=None, attempt=None):
        snapshot = self._snapshot(observation, page, self.revision + 1)
        if purchase_operation is not None:
            snapshot["purchase_operation"] = purchase_operation
        self._current_snapshot = snapshot
        self.cache_spend_extras(observation, page=snapshot["page"], observed_at=snapshot["observed_at"])
        if attempt is not None:
            self.record_attempt(snapshot["observation"] if attempt.observed else None, attempt,
                                inventory=InventoryReading(snapshot, self.revision))
