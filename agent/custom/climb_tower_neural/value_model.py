"""Compact native actor and potential scoring for tower decisions."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .critic.environment import legal_actions, sim
from .critic.features import encode_actions
from .event_rules import RULES
from .joint._actor import JointActor
from .joint.history import JointObservationIncomplete
from .joint.inputs import prepare_inputs
from .joint.note_rules import load_rules
from .paths import MODULE_ROOT
from .scoring import ActionScore, Decision

if TYPE_CHECKING:
    from .joint.runtime import JointRuntime
    from .joint.shelf import PreparedShop


EVENT_VALUE_SAMPLES = RULES["policy"]["value_samples"]
EVENT_VALUE_METHOD = "exact_outcomes_next_policy_value_v1"
EVENT_SEED_DOMAIN = "tower_event_public_outcomes_v1"


def canonical_seed(*parts) -> int:
    """Domain-separated seed; never incorporates model IDs or checkpoints."""
    payload = json.dumps(parts, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def _last_best(values):
    """Exact numerical ties go to the last candidate in visible UI order."""
    return max(range(len(values)), key=lambda index: (float(values[index]), index))


def _ordinary_total(state):
    """The displayed potential total includes the six initial core levels."""
    return 6 + sim.score(state)


class ValueModel:
    """The loaded checkpoint, scoring each menu with the task's concerto weight."""

    def __init__(self, *, joint: JointRuntime | None = None):
        self.root = MODULE_ROOT
        self.joint = joint
        self.concerto_weight = 0.0
        selection = json.loads((self.root / "model.json").read_text(encoding="utf-8-sig"))
        self.checkpoint = self.root / selection["checkpoint"]
        self.model_id = selection.get("model_id", self.checkpoint.stem)
        self.actor = JointActor.load(self.checkpoint)

    def _pure_scores(self, state, actions, preset):
        return self.actor.pure_core.predict_menu(encode_actions(state, actions, preset))

    def initial_expected_total(self, state, preset):
        if self.concerto_weight != 0:
            return None
        return _ordinary_total(state) + float(max(
            self._pure_scores(state, legal_actions(state), preset)[0]))

    def decide(self, state, actions, preset, *, routes=None, shop_menu: PreparedShop | None = None):
        """Score one visible menu; missing note facts fall back to potential scoring and keep the reason."""
        if shop_menu is not None:
            state, actions = shop_menu.state, shop_menu.actions
        weight = self.concerto_weight
        roots = fallback_reason = None
        if shop_menu is not None and not shop_menu.shelf.completeness.fields_complete:
            fallback_reason = "shop_note_fields_incomplete"
        elif self.joint is not None:
            try:
                roots = self.joint.prepare_scoring(state, routes, shop_menu=shop_menu)
            except JointObservationIncomplete as error:
                fallback_reason = str(error)
        effective = 0.0 if fallback_reason else weight
        if effective == 0:
            decision = self._decide_pure(state, actions, preset, routes)
        else:
            decision = self._decide_joint(state, actions, preset, roots, weight)
        return replace(decision, model_id=self.model_id,
                       concerto_weight=weight, effective_concerto_weight=effective, fallback_reason=fallback_reason)

    def _decide_joint(self, state, actions, preset, roots, weight):
        inputs = prepare_inputs(roots, actions, preset, weight)
        masses = np.asarray([mass for _root, _belief, mass in roots], dtype=np.float64)
        started = perf_counter()
        output = self.actor.predict(inputs)
        values = {}
        for key, matrix in output.items():
            if not np.isfinite(matrix).all():
                raise ValueError(f"compact 动作输出含非有限值：{key}")
            values[key] = np.average(matrix, axis=0, weights=masses)
        # Native remaining values are added to the current ordinary/concerto totals.
        current_potential = float(np.average([_ordinary_total(root.core) for root, *_ in roots], weights=masses))
        current_concerto = float(np.average([sum(load_rules().concerto_levels(root.notes, root.setup))
                                             for root, *_ in roots], weights=masses))
        current_value = current_potential + weight * current_concerto
        selected = int(np.argmax(values["q"]))
        rows = tuple(ActionScore(action, float(q), float(q), current_value + float(q), float(ordinary), float(concerto))
            for action, q, ordinary, concerto in zip(actions, values["q"], values["delta_u"], values["delta_l"]))
        chosen = rows[selected]
        expected = (float(current_potential + chosen.ordinary_return), current_concerto + chosen.concerto_return)
        return Decision(chosen, sim.score(state), rows, expected_final_levels=expected,
            evaluation=dict(evaluation_route_count=len(roots), evaluation_method="compact_native_value_actor",
                evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3)))

    def event_values(self, state, actions, preset, routes=None):
        """Enumerate event effects, then value the next trained decision roots.

        Event candidate IDs never enter the frozen direct-Q network. Identical
        projected afterstates share one estimate. Outcome probabilities and the
        two possible bound support roles are exact; only forced future draws
        use the recorded common random samples.
        """
        started = perf_counter()
        samples = EVENT_VALUE_SAMPLES
        routes = routes or ((state, Fraction(1)),)
        # A hidden floor is a distribution, not the representative route used by the tracker.
        if len(routes) == 1:
            seed_state = sim.to_jsonable(replace(routes[0][0], eventOptions=()))
        else:
            seed_state = sorted((canonical_seed(sim.to_jsonable(replace(route, eventOptions=()))),
                                 str(probability)) for route, probability in routes)
        seed = canonical_seed(EVENT_SEED_DOMAIN, seed_state)
        seeds = [canonical_seed(EVENT_SEED_DOMAIN, seed, index) for index in range(samples)]
        distributions = []
        afterstates = {}
        for action in actions:
            distribution = {}
            for n, d, delta, rarity, scope in sim.EVENT_DATA[state.eventId][2][action.index][1]:
                if not n:
                    continue
                for route, route_probability in routes:
                    base = replace(route, phase="ADVANCE", eventId=0, eventOptions=(), coins=route.coins + delta)
                    probability = Fraction(n, d) * route_probability
                    if rarity == "none":
                        branches = ((base, probability),)
                    else:
                        roles = (2, 3) if scope == "support_random" else (0,)
                        branches = tuple((replace(base, phase="DRAW",
                            source=sim.Source(rarity, "bound" if role else "main" if scope == "main" else "any", role)),
                            probability / len(roles)) for role in roles)
                    for after, mass in branches:
                        distribution[after] = distribution.get(after, Fraction()) + mass
                        afterstates.setdefault(after, [])
            distributions.append(distribution)

        roots = {}
        for after, observations in afterstates.items():
            for sample_seed in seeds:
                next_state = sim.advance_to_decision(after, Random(sample_seed))
                if next_state.phase == "END":
                    observations.append((None, sim.score(next_state) - sim.score(state)))
                else:
                    roots.setdefault(next_state, legal_actions(next_state))
                    observations.append((next_state, sim.score(next_state) - sim.score(state)))

        root_values = {}
        for root, root_actions in roots.items():
            # Forecast the action the actor would take at this root. The
            # final-shop preference adjustment is not an extra level of reward.
            forecasts, preferences = self._pure_scores(root, root_actions, preset)
            root_values[root] = float(forecasts[np.argmax(preferences)])
        continuation = {after: sum(reward + (root_values[root] if root is not None else 0.0)
                                    for root, reward in observations) / samples
                        for after, observations in afterstates.items()}
        values = np.asarray([sum(float(mass) * continuation[after] for after, mass in distribution.items())
                             for distribution in distributions], dtype=np.float64)
        return values, dict(evaluation_method=EVENT_VALUE_METHOD, evaluation_samples=samples,
                            evaluation_seed=f"{seed:016x}",
                            evaluation_sample_seeds=[f"{value:016x}" for value in seeds],
                            evaluation_outcomes="exact_probability_enumeration", evaluation_route_count=len(routes),
                            evaluation_afterstates=len(afterstates), evaluation_next_roots=len(roots),
                            evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3))

    def _decide_pure(self, state, actions, preset, routes):
        physical = actions
        if state.phase == "SHOP":
            # The potential core scores one drink per (role, price) in simulator order.
            # Multiple shelf slots may execute that action; the first matching slot wins.
            slots = {}
            for action in physical:
                slots.setdefault(replace(action, key=""), action)
            actions = tuple(action for action in legal_actions(state) if action in slots)
        event = state.phase == "EVENT"
        if event:
            forecasts, evaluation = self.event_values(state, actions, preset, routes)
            preferences = forecasts
        elif routes:
            forecasts, preferences = np.average([self._pure_scores(route, actions, preset) for route, _ in routes],
                                                axis=0, weights=[float(p) for _, p in routes])
            evaluation = dict(evaluation_route_count=len(routes))
        else:
            forecasts, preferences = self._pure_scores(state, actions, preset)
            evaluation = {}
        index = _last_best(preferences) if event else int(np.argmax(preferences))
        selected = slots[actions[index]] if state.phase == "SHOP" else actions[index]
        current_value = _ordinary_total(state)
        by_action = dict(zip(actions, zip(forecasts, preferences)))
        values = []
        chosen = None
        for action in physical:
            canonical = replace(action, key="") if state.phase == "SHOP" else action
            scores = by_action.get(canonical)
            value, preference = map(float, scores) if scores is not None else (None, None)
            row = ActionScore(action, value, preference, current_value + value if value is not None else None, value)
            values.append(row)
            if action == selected:
                chosen = row
        return Decision(chosen, sim.score(state), tuple(values),
            tie_break="last_ui_index" if event else "first_action_index", evaluation=evaluation)
