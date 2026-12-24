"""Exact public note posterior for NoteStateSpace v5/r3, sections 3.3 and 5.

condition() accepts one observed 13-type change. A battle (or the battle that also
pays the opening package) updates B counts and surprise memory, a random event
reward updates E counts, and specified gains, purchases and payments change
neither. Package orders are summed by a finite surprise DP; the full support is
kept in float64 without particles, sampling or a posterior-size cutoff.
The Actor receives every joint candidate and its weight through candidate_table().
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math

from . import note_kernel as kernel


BATTLE_NOTE_UNIT = 3


class IncompatibleNoteObservation(ValueError):
    """The complete public observation has zero probability under this model."""


@dataclass(frozen=True, slots=True)
class PosteriorBranch:
    latent: kernel.NoteLatent
    weight: float


@lru_cache(maxsize=1024)
def _surprise_endpoints(used, failures, packages, successes):
    """Sum all package-order paths, retaining the final failure memory."""
    states = {(used, failures): 1.0}
    for _ in range(packages):
        following = defaultdict(float)
        for (r, f), mass in states.items():
            if r == 4:
                following[4, 0] += mass
                continue
            probability = min(f + 1, 5) / 5
            if r < used + successes:
                following[r + 1, 0] += mass * probability
            if probability < 1:
                following[r, f + 1] += mass * (1 - probability)
        states = following
    return tuple((r, f, mass) for (r, f), mass in states.items() if r == used + successes and mass > 0)


@lru_cache(maxsize=4096)
def _package_decompositions(units, packages, successes):
    """delta/3 = ordinary_count + 3*upgraded_count, summed without orders."""
    active = tuple(i for i, value in enumerate(units) if value)
    choices = [0] * 13
    results = []

    def visit(position, remaining):
        if position == len(active):
            if remaining:
                return
            upgraded = tuple(choices)
            ordinary = tuple(value - 3 * count for value, count in zip(units, upgraded))
            increment = tuple(a + s for a, s in zip(ordinary, upgraded))
            if sum(increment) != packages:
                return
            multiplicity = math.factorial(successes) * math.factorial(packages - successes)
            for value in (*ordinary, *upgraded):
                multiplicity //= math.factorial(value)
            results.append((increment, multiplicity))
            return
        index = active[position]
        for count in range(min(units[index] // 3, remaining) + 1):
            choices[index] = count
            visit(position + 1, remaining - count)
        choices[index] = 0

    visit(0, successes)
    return tuple(results)


@lru_cache(maxsize=16384)
def _ordered_type_probability(previous, increment, drop, preferred):
    """Probability of ONE ordered type sequence; its counts are sufficient."""
    if any(value and index not in drop for index, value in enumerate(increment)):
        return 0.0
    complement = tuple(index for index in drop if index not in preferred)
    groups = ((preferred, 4 / 5), (complement, 1 / 5)) if preferred and complement else ((drop, 1.0),)
    probability = 1.0
    for pool, gate in groups:
        count = sum(increment[i] for i in pool)
        probability *= gate ** count
        denominator = 7 * len(pool) + sum(previous[i] for i in pool)
        for offset in range(count):
            probability /= denominator + offset
        for index in pool:
            for offset in range(increment[index]):
                probability *= 7 + previous[index] + offset
    return probability


def is_battle_amount(value):
    return value >= 0 and value % BATTLE_NOTE_UNIT == 0


def battle_amounts(minimum, maximum):
    start = (minimum + BATTLE_NOTE_UNIT - 1) // BATTLE_NOTE_UNIT * BATTLE_NOTE_UNIT
    return range(start, maximum + 1, BATTLE_NOTE_UNIT)


@lru_cache(maxsize=16384)
def _b_transitions(previous, used, failures, packages, delta, drop, preferred):
    if not all(is_battle_amount(value) for value in delta):
        return ()
    units = tuple(value // BATTLE_NOTE_UNIT for value in delta)
    difference = sum(units) - packages
    if difference < 0 or difference % 2:
        return ()
    successes = difference // 2
    if successes > min(packages, 4 - used):
        return ()
    endpoints = _surprise_endpoints(used, failures, packages, successes)
    results = []
    for increment, multiplicity in _package_decompositions(units, packages, successes):
        probability = _ordered_type_probability(previous, increment, drop, preferred) * multiplicity
        if probability:
            counts = tuple(a + b for a, b in zip(previous, increment))
            results.extend((counts, r, f, probability * mass) for r, f, mass in endpoints)
    return tuple(results)


def _battle_cases(state, floor):
    if floor in kernel.BOSS_FLOORS:
        success = float(kernel.boss_success_probability(state))
        if success < 1:
            yield 2, True, 1 - success
        yield 5, False, success
    else:
        yield kernel.ordinary_package_count(state, floor), state.boss_need_recovery, 1.0


@dataclass(frozen=True)
class PublicNoteBelief:
    drop: tuple[int, ...]
    preferred: tuple[int, ...]
    branches: tuple[PosteriorBranch, ...]
    completed_battles: tuple[int, ...] = ()

    @classmethod
    def initial(cls, pools):
        """The prior once the opening supply, which reveals no posterior evidence, is known."""
        drop = tuple(sorted(pools.D))
        return cls(drop, tuple(note for note in drop if note in pools.C),
            tuple(PosteriorBranch(replace(state, supply_issued=True), float(mass))
                  for state, mass in kernel.allocation_prior()))

    def condition(self, source, delta, floor=0):
        """Condition once; a zero-mass alternative contributes no posterior."""
        opening, battle = source == "opening_battle", source in ("battle", "opening_battle")
        if source == "event_random":
            multiplicity = math.factorial(sum(delta)) // math.prod(math.factorial(value) for value in delta)
        masses = defaultdict(float)
        for branch in self.branches:
            state, weight = branch.latent, branch.weight
            if opening and state.opening_issued:
                raise IncompatibleNoteObservation("The opening package was already observed")
            if battle:
                for packages, recovery, probability in _battle_cases(state, floor):
                    for counts, r, f, likelihood in _b_transitions(state.type_counts_B,
                            state.surprise_used, state.surprise_failures,
                            packages + int(opening), delta, self.drop, self.preferred):
                        following = replace(state, surprise_used=r, surprise_failures=f,
                            boss_need_recovery=recovery, type_counts_B=counts,
                            opening_issued=state.opening_issued or opening)
                        masses[following] += weight * probability * likelihood
            elif source == "event_random":
                probability = _ordered_type_probability(state.type_counts_E, delta, self.drop, self.preferred)
                probability *= multiplicity
                if probability:
                    counts = tuple(a + b for a, b in zip(state.type_counts_E, delta))
                    masses[replace(state, type_counts_E=counts)] += weight * probability
            else:
                # Conditional on the observed inventory, payment probabilities
                # do not depend on historical type counts or surprise memory.
                masses[state] += weight
        total = math.fsum(masses.values())
        if total <= 0:
            return None, 0.0
        branches = tuple(PosteriorBranch(state, mass / total) for state, mass in masses.items() if mass > 0)
        updated = replace(self, branches=branches,
                          completed_battles=self.completed_battles + ((floor,) if battle else ()))
        return updated, total if battle or source == "event_random" else 1.0

    def battle_total_candidates(self, floor, *, opening_included):
        """Aggregate amounts worth considering when only a mixed interval is visible."""
        opening = int(opening_included)
        return {BATTLE_NOTE_UNIT * (packages + opening + 2 * successes)
                for branch in self.branches
                for packages, _recovery, chance in _battle_cases(branch.latent, floor) if chance > 0
                for successes in range(min(packages + opening, 4 - branch.latent.surprise_used) + 1)}

    def candidate_table(self):
        """All correlated candidates + weights, suitable for weighted memory."""
        values = []
        for branch in self.branches:
            state = branch.latent
            # Fixed 36-column order consumed by the shipped posterior encoder.
            values.append((state.bonus_budget, state.early_extra_floor or 0,
                state.middle_extra_floor or 0, *state.late_extra_floors,
                state.surprise_used, state.surprise_failures, int(state.boss_need_recovery),
                int(state.opening_issued), int(state.supply_issued),
                *state.type_counts_B, *state.type_counts_E))
        return {"values": tuple(values), "weights": tuple(branch.weight for branch in self.branches)}
