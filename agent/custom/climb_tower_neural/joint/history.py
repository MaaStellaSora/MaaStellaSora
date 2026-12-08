"""Condition the shipped full note posterior on confirmed Maa observations.

The kernel normalises each observation. Keep its evidence likelihood as well:
route alternatives must be weighted by their conditional note evidence, not by
an independently normalised note marginal.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import math

from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.note_belief import (
    NoteObservation, PosteriorBranch, PublicNoteBelief, battle_amounts, is_battle_amount,
)
from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.note_kernel import (
    BATTLE_FLOORS, NOTE_COORDINATES, ZERO_NOTES, note_coordinate, pools_for,
)


class JointObservationIncomplete(ValueError):
    pass


def _bounded_vectors(options, total):
    """Enumerate all bounded allocations, retaining their full support."""
    suffix_min = [0] * (len(NOTE_COORDINATES) + 1)
    suffix_max = [0] * (len(NOTE_COORDINATES) + 1)
    for index in reversed(NOTE_COORDINATES):
        if not options[index]:
            return
        suffix_min[index] = suffix_min[index + 1] + min(options[index])
        suffix_max[index] = suffix_max[index + 1] + max(options[index])
    values = list(ZERO_NOTES)

    def visit(index, remaining):
        if index == len(NOTE_COORDINATES):
            if remaining == 0:
                yield tuple(values)
            return
        for value in options[index]:
            following = remaining - value
            if suffix_min[index + 1] <= following <= suffix_max[index + 1]:
                values[index] = value
                yield from visit(index + 1, following)

    yield from visit(0, total)


class JointHistory:
    def __init__(self, melody_ids):
        self.melody_ids = dict(melody_ids)
        self.intervals = []
        self._operations = set()
        self._cache = {}

    @property
    def revision(self):
        """Identify the accepted history for event decision caching."""
        return len(self.intervals)

    def append(self, interval):
        operation = (interval.source_type, interval.operation_id)
        if operation in self._operations:
            return
        self.intervals.append(deepcopy(interval))
        self._operations.add(operation)
        self._cache.clear()

    def _counts(self, mapping, fallback=ZERO_NOTES):
        return tuple(mapping.get(melody) if mapping.get(melody) is not None else fallback[note_coordinate(note)]
            for note, melody in sorted((note, melody) for melody, note in self.melody_ids.items()))

    def _transactions(self, source, effect, before, remaining, drop, *, followed_by_battle, last):
        """Enumerate E/payment interpretations consistent with the visible net delta."""
        if source.purchase is not None:
            note, count = source.purchase.note_id, source.purchase.quantity
            delta = list(ZERO_NOTES)
            delta[note_coordinate(int(note))] = int(count)
            yield "buy", tuple(delta), 1.0
            return
        if effect is None:
            yield "specified", ZERO_NOTES, 1.0
            return
        count = int(effect.count)
        numerator, denominator = effect.probability
        probability = numerator / denominator
        if probability < 1:
            yield "specified", ZERO_NOTES, 1 - probability
        if effect.selection == "specified":
            delta = list(ZERO_NOTES)
            delta[note_coordinate(self.melody_ids[effect.melody])] = count
            yield "specified", tuple(delta), probability
            return
        spending = effect.operation == "spend"
        options = []
        for index, observed in enumerate(remaining):
            if spending:
                if before[index] is None:
                    raise JointObservationIncomplete("随机支付前有未确认音符库存")
                choices = range(min(before[index], count) + 1)
                if last and not followed_by_battle:
                    choices = [value for value in choices if observed + value == 0]
                elif followed_by_battle:
                    choices = [value for value in choices if is_battle_amount(observed + value)]
            elif index in drop:
                choices = range(count + 1)
                if last:
                    choices = [value for value in choices if observed == value] if not followed_by_battle else [
                        value for value in choices if is_battle_amount(observed - value)]
            else:
                choices = (0,)
            options.append(tuple(choices))
        total = sum(before) if spending else None
        if spending and total < count:
            return
        for allocation in _bounded_vectors(options, count):
            chance = probability
            if spending:
                chance *= math.prod(math.comb(before[index], value) for index, value in enumerate(allocation)) / math.comb(total, count)
            yield "payment" if spending else "event_random", tuple(-n if spending else n for n in allocation), chance

    def _battle_deltas(self, belief, source, remaining, suffix, effects, drop, floor):
        """Bound a battle by the observed net change and the later transactions.

        A later payment can consume notes just dropped by this battle. Enumerate
        the compatible battle totals here; its payment probability is evaluated
        only when replay reaches that payment with the updated inventory.
        """
        lower, upper, totals = list(ZERO_NOTES), list(ZERO_NOTES), {0}
        for later_source, descriptor in zip(suffix, effects):
            if later_source.purchase is not None:
                note, count = later_source.purchase.note_id, later_source.purchase.quantity
                count = int(count)
                indices = (note_coordinate(int(note)),)
                certain = True
            elif descriptor:
                numerator, denominator = descriptor.probability
                if numerator == 0:
                    continue
                count = int(descriptor.count)
                spending = descriptor.operation == "spend"
                count = -count if spending else count
                indices = ((note_coordinate(self.melody_ids[descriptor.melody]),)
                    if descriptor.selection == "specified" else NOTE_COORDINATES if spending else drop)
                certain = numerator == denominator
            else:
                continue
            changes = (count,) if certain else (0, count)
            totals = {a + b for a in totals for b in changes}
            for index in indices:
                lower[index] += min(changes) if len(indices) == 1 else min(0, count)
                upper[index] += max(changes) if len(indices) == 1 else max(0, count)
        options = []
        for index, observed in enumerate(remaining):
            minimum, maximum = max(0, observed - upper[index]), observed - lower[index]
            options.append(tuple(battle_amounts(minimum, maximum))
                if index in drop else (0,) if minimum <= 0 <= maximum else ())
        battle_totals = belief.battle_total_candidates(floor, opening_included=bool(source.opening_included))
        compatible_totals = battle_totals & {sum(remaining) - total for total in totals}
        for total in sorted(compatible_totals):
            yield from _bounded_vectors(options, total)

    def _apply_interval(self, belief, interval, inventory, core_floor):
        sources = interval.history_sources
        battles = [source for source in sources if source.kind == "battle"]
        if len(battles) > 1:
            raise JointObservationIncomplete("一条音符区间跨过多场战斗，缺少中间库存")
        drop = {note_coordinate(note) for note in belief.drop_ids}
        possible = set(drop) if battles else set()
        effects = tuple(source.note_effect for source in sources)
        for source, descriptor in zip(sources, effects):
            if descriptor and descriptor.operation == "spend":
                possible.update(index for index, value in enumerate(inventory) if value is None or value > 0)
            elif descriptor and descriptor.selection == "specified":
                possible.add(note_coordinate(self.melody_ids[descriptor.melody]))
            elif descriptor:
                possible.update(drop)
            elif source.purchase is not None:
                possible.add(note_coordinate(int(source.purchase.note_id)))
        before = self._counts(interval.before_counts, inventory)
        after = self._counts(interval.after_counts, tuple(None if index in possible else value
            for index, value in enumerate(before)))
        if any(before[index] is None or after[index] is None for index in possible):
            raise JointObservationIncomplete("音符来源区间缺少必要的前后库存：" + str(interval.operation_id))
        if any(before[index] is not None and after[index] is not None and before[index] != after[index]
               for index in NOTE_COORDINATES if index not in possible):
            return None, 0.0, after
        delta = tuple(after[index] - before[index] if index in possible else 0 for index in NOTE_COORDINATES)
        # No hidden-route position is sampled. A single observed natural reward
        # advances the fixed battle sequence; a conflicting clear HUD rejects it.
        next_floor = next((floor for floor in BATTLE_FLOORS
            if floor not in belief.completed_battles), None)
        battle_floor = None
        if battles:
            battle_floor = battles[0].floor or next_floor
            if battle_floor != next_floor or battle_floor > core_floor:
                return None, 0.0, after
        outcomes = []

        def visit(index, current, counts, residual, mass):
            if index == len(sources):
                if not any(residual):
                    outcomes.append((current, mass))
                return
            source = sources[index]
            last = index == len(sources) - 1
            if source.kind == "battle":
                outcome_kind = "opening_battle" if source.opening_included else "battle"
                deltas = (residual,) if last else self._battle_deltas(current, source, residual,
                    sources[index + 1:], effects[index + 1:], drop, battle_floor)
                changes = ((outcome_kind, delta, 1.0) for delta in deltas)
            else:
                followed_by_battle = (index == len(sources) - 2 and sources[-1].kind == "battle")
                changes = self._transactions(source, effects[index], counts, residual, drop,
                    followed_by_battle=followed_by_battle, last=last or followed_by_battle)
            for outcome_kind, change, chance in changes:
                if chance <= 0:
                    continue
                remainder = tuple(a - b for a, b in zip(residual, change))
                if last and any(remainder):
                    continue
                following, likelihood = current.observe_with_likelihood(
                    NoteObservation(source=outcome_kind, floor=battle_floor if source.kind == "battle"
                        else source.floor or interval.floor or 0, delta=change))
                if following is not None:
                    changed = tuple(None if value is None else value + change[i] for i, value in enumerate(counts))
                    visit(index + 1, following, changed, remainder, mass * chance * likelihood)

        visit(0, belief, before, delta, 1.0)
        total = math.fsum(mass for _, mass in outcomes)
        if total <= 0:
            return None, 0.0, after
        masses = defaultdict(float)
        for outcome, weight in outcomes:
            for branch in outcome.branches:
                masses[branch.latent] += weight * branch.weight
        branches = tuple(PosteriorBranch(state, mass / total)
            for state, mass in masses.items() if mass > 0)
        # Candidate states carry all sufficient B/E and surprise history. An
        # ambiguous decomposition is not exposed as one invented history token.
        common = outcomes[0][0]
        observations = common.observations if len(outcomes) == 1 else belief.observations
        return replace(common, branches=branches, observations=observations), total, after

    def belief(self, setup, initial, core_floor):
        key = (setup, int(core_floor))
        if key in self._cache:
            return self._cache[key]
        pools = pools_for(setup)
        belief = PublicNoteBelief.initial(pools.D, pools.C)
        belief = belief.observe(source="supply", delta=initial)
        weight, inventory = 1.0, tuple(initial)
        for interval in self.intervals:
            belief, evidence, inventory = self._apply_interval(
                belief, interval, inventory, core_floor)
            if belief is None:
                return None, 0.0
            weight *= evidence
        result = (belief, weight)
        self._cache[key] = result
        return result
