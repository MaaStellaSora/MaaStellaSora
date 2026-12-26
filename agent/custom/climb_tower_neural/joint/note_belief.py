"""Posterior over surprise streaks, boss recovery and extra packages (note rules v8).

A mixed observation may have several decompositions. Sum their likelihoods
before conditioning the history. Note types are independent draws from the
same pools throughout a game.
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
            probability = min(21 + 20 * f, 100) / 100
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


@lru_cache(maxsize=1024)
def _type_probabilities(drop, preferred):
    others = tuple(index for index in drop if index not in preferred)
    groups = ((preferred, 0.8), (others, 0.2)) if preferred and others else ((drop, 1.0),)
    chances = [0.] * len(kernel.NOTE_COORDINATES)
    for pool, gate in groups:
        for index in pool:
            chances[index] = gate / len(pool)
    return tuple(chances)


def _ordered_probability(counts, chances):
    return math.prod(p ** count for p, count in zip(chances, counts) if count)


def is_battle_amount(value):
    return value >= 0 and value % BATTLE_NOTE_UNIT == 0


def battle_amounts(minimum, maximum):
    start = (minimum + BATTLE_NOTE_UNIT - 1) // BATTLE_NOTE_UNIT * BATTLE_NOTE_UNIT
    return range(start, maximum + 1, BATTLE_NOTE_UNIT)


@lru_cache(maxsize=16384)
def _b_transitions(used, failures, packages, delta, drop, preferred):
    if not all(is_battle_amount(value) for value in delta):
        return ()
    units = tuple(value // BATTLE_NOTE_UNIT for value in delta)
    difference = sum(units) - packages
    if difference < 0 or difference % 2:
        return ()
    successes = difference // 2
    if successes > min(packages, 4 - used):
        return ()
    chances = _type_probabilities(drop, preferred)
    likelihood = math.fsum(multiplicity * _ordered_probability(increment, chances)
                           for increment, multiplicity in _package_decompositions(units, packages, successes))
    if not likelihood:
        return ()
    return tuple((r, f, likelihood * mass) for r, f, mass in _surprise_endpoints(used, failures, packages, successes))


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
            tuple(PosteriorBranch(state, float(mass))
                  for state, mass in kernel.allocation_prior()))

    def condition(self, source, delta, floor=0):
        """Condition once; a zero-mass alternative contributes no posterior."""
        opening, battle = source == "opening_battle", source in ("battle", "opening_battle")
        if source == "event_random":
            # The draw does not change surprise memory. Its likelihood still
            # distinguishes the possible lead elements and mixed intervals.
            multiplicity = math.factorial(sum(delta)) // math.prod(math.factorial(value) for value in delta)
            chance = multiplicity * _ordered_probability(delta, _type_probabilities(self.drop, self.preferred))
            return (self, chance) if chance else (None, 0.0)
        if not battle:
            return self, 1.0
        masses = defaultdict(float)
        for branch in self.branches:
            state = branch.latent
            if opening and state.opening_issued:
                raise IncompatibleNoteObservation("The opening package was already observed")
            for packages, recovery, probability in _battle_cases(state, floor):
                for r, f, likelihood in _b_transitions(state.surprise_used, state.surprise_failures,
                        packages + int(opening), delta, self.drop, self.preferred):
                    following = replace(state, surprise_used=r, surprise_failures=f,
                        boss_need_recovery=recovery, opening_issued=state.opening_issued or opening)
                    masses[following] += branch.weight * probability * likelihood
        total = math.fsum(masses.values())
        if total <= 0:
            return None, 0.0
        branches = tuple(PosteriorBranch(state, mass / total) for state, mass in masses.items() if mass > 0)
        return replace(self, branches=branches, completed_battles=(*self.completed_battles, floor)), total

    def battle_total_candidates(self, floor, *, opening_included):
        """Aggregate amounts worth considering when only a mixed interval is visible."""
        opening = int(opening_included)
        return {BATTLE_NOTE_UNIT * (packages + opening + 2 * successes)
                for branch in self.branches
                for packages, _recovery, chance in _battle_cases(branch.latent, floor) if chance > 0
                for successes in range(min(packages + opening, 4 - branch.latent.surprise_used) + 1)}
