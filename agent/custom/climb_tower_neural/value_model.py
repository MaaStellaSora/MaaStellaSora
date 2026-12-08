"""Compact native actor and potential scoring for tower decisions."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from fractions import Fraction
from random import Random
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .critic.environment import PublicState, Action, legal_actions, sim
from .critic.features import FEATURE_VERSION
from .critic.network import MODEL_VERSION
from .critic.policy import QPolicy
from .critic.presets import Preset, canonical_seed
from .critic.features import encode_actions
from .deployment_preset import DeploymentPreset
from .event_policy import EVENT_POLICY_ID, EVENT_VALUE_SAMPLES, select_last_best
from .joint import adapter
from .joint._actor import JointActor
from .joint.history import JointObservationIncomplete
from .joint.vendor.actor.NeuralNetwork.trainer.stella.note_rules import load_rules

if TYPE_CHECKING:
    from .joint.runtime import JointRuntime

EVENT_VALUE_METHOD = "exact_outcomes_next_policy_value_v1"
# Keep identical future draws across checkpoint upgrades for the same public menu.
EVENT_SEED_DOMAIN = "tower_event_public_outcomes_v1"


@dataclass(frozen=True)
class _ScoringTask:
    concerto_weight: float
    observations: JointRuntime | None

        checkpoint_rules = actor.model.metadata.get("rules_version")
        if checkpoint_rules and checkpoint_rules != sim.MODEL_VERSION:
            raise ValueError(f"模型规则 {checkpoint_rules} 与模块规则 {sim.MODEL_VERSION} 不一致。")
        self.versions = {
            "policy_mode": "potential_only", "model_id": model_id,
            "event_policy_id": EVENT_POLICY_ID,
            "event_evaluation_method": EVENT_VALUE_METHOD,
            "state_schema_version": sim.MODEL_VERSION,
            "observation_adapter_version": "identity_ordered_pools_r4_v1",
            "action_schema_version": "potential_actions_v1",
            "objective": {"id": "terminal_ordinary_potential_score_v1",
                          "direction": "maximize", "aggregation": "weighted_sum",
                          "weights": {"ordinary_potential_score": 1}},
            "value_semantics": actor.model.metadata.get("value_semantics"),
            "feature_version": FEATURE_VERSION, "network_version": MODEL_VERSION,
            "rules_version": sim.MODEL_VERSION, "policy": "direct_argmax",
            "checkpoint_rules_version": checkpoint_rules,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }

def _current_concerto(root):
    state = root.public_state
    levels = load_rules().concerto_levels(state.notes, state.setup.main_disc_ids)
    return sum(levels)


class ValueModel:
    prepare_shop = staticmethod(adapter.prepare_shop)

    @staticmethod
    def preset(value):
        if value is None or isinstance(value, Preset):
            return value
        if not isinstance(value, dict):
            value = {"name": "Maa preset", "pools": value}
        preset_type = DeploymentPreset if value.get("deployment_only", False) else Preset
        return preset_type.from_dict(value)

    @classmethod
    def initial(cls, preset):
        return sim.initial_from_pools(cls.preset(preset).pools)

    @staticmethod
    def state(value):
        return value if isinstance(value, PublicState) else sim.state_from_dict(value)

    @staticmethod
    def actions(state):
        return legal_actions(ValueModel.state(state))
    def __init__(self, plugin_dir=None, concerto_weight=0, *, observations=None):
        self.root = Path(plugin_dir or Path(__file__).resolve().parent)
        self.configure_task(concerto_weight, observations)
        selection = json.loads((self.root / "model.json").read_text(encoding="utf-8-sig"))
        self.checkpoint = self.root / selection["checkpoint"]
        self.model_id = selection.get("model_id", self.checkpoint.stem)
        self.actor = JointActor.load(self.checkpoint)

    @staticmethod
    def prepare_actions(state, candidates, decision_context):
        """Return the prepared state, legal candidates, and visible shop slots."""
        from .potential_adapter import prepare_actions
        return prepare_actions(state, candidates, decision_context)
    def configure_task(self, concerto_weight, observations):
        self._task = _ScoringTask(float(concerto_weight), observations)

    @staticmethod
    def prepare_core(candidates, decision_context):
        from .potential_adapter import prepare_core
        return prepare_core(candidates, decision_context)
    @property
    def concerto_weight(self):
        return self._task.concerto_weight

    def _pure_scores(self, state, actions, preset):
        return self.actor.pure_core.predict_menu(encode_actions(state, actions, preset))

    def values(self, state, actions=None, preset=None):
        state = self.state(state)
    def initial_expected_total(self, state, preset):
        if self.concerto_weight != 0:
            return None
        return self.objective_current_value(state) + float(max(
            self._pure_scores(state, legal_actions(state), preset)[0]))

    def decide(self, state, actions=None, preset=None, *, decision_context=None, routes=None,
               shop_menu: adapter.PreparedShop | None = None):
        if shop_menu is not None:
            state, actions = shop_menu.state, shop_menu.actions
        actions = legal_actions(state) if actions is None else tuple(actions)
        return self.actor.values(state, actions, self.preset(preset))
        preset = self.preset(preset)
        context = decision_context or {}
        task = self._task
        weight = task.concerto_weight
        fallback_reason = None
        roots = None
        if shop_menu is not None and not shop_menu.shelf.completeness.fields_complete:
            fallback_reason = "shop_note_fields_incomplete"
        elif actions and task.observations is not None:
            try:
                roots, fallback_reason = task.observations.prepare_scoring(
                    state, context, routes, concerto_weight=weight, shop_menu=shop_menu)
            except JointObservationIncomplete as error:
                fallback_reason = str(error)
        if roots is None and actions and weight and not fallback_reason:
            reason = (shop_menu.note_observation_reason if shop_menu is not None
                      else context.get("note_observation", {}).get("reason"))
            fallback_reason = reason or "joint_inputs_unavailable"
        effective = 0.0 if fallback_reason else weight
        if not actions:
            objective = self.objective_current_value(state) if effective == 0 else None
            decision = Decision(None, sim.score(state), objective_current_value=objective)
        elif effective == 0:
            decision = self._decide_pure(state, actions, preset, decision_context=context, routes=routes)
        else:
            if not roots:
                raise ValueError("Joint scoring requires public note observations")
            masses = np.asarray([float(root[2]) for root in roots], dtype=np.float64)
            inputs = adapter.prepare_inputs(roots, actions, preset, weight=effective)
            decision = self._decide_joint(state, actions, inputs, masses, effective)
        return replace(decision, model_id=self.model_id,
                       concerto_weight=weight, effective_concerto_weight=effective, fallback_reason=fallback_reason)

    def _decide_joint(self, state, actions, inputs, masses, weight):
        started = perf_counter()
        output = self.actor.predict(inputs)
        values = {}
        for key, matrix in output.items():
            if not np.isfinite(matrix[inputs["mask"]]).all():
                raise ValueError(f"compact 动作输出含非有限值：{key}")
            values[key] = np.average(matrix, axis=0, weights=masses)
        # Native remaining values are added to the current ordinary/concerto totals.
        # The ordinary total includes the six initial core levels.
        roots = inputs["roots"]
        current_potential = float(np.average([6 + sim.score(root.public_state.core) for root in roots], weights=masses))
        current_concerto = float(np.average([_current_concerto(root) for root in roots], weights=masses))
        current_value = current_potential + weight * current_concerto
        selected = int(np.argmax(values["q"]))
        rows = tuple(ActionScore(action, float(q), float(q), current_value + float(q), float(ordinary), float(concerto))
            for action, q, ordinary, concerto in zip(actions, values["q"], values["delta_u"], values["delta_l"]))
        chosen = rows[selected]
        expected = (float(current_potential + chosen.ordinary_return), current_concerto + chosen.concerto_return)
        return Decision(chosen, sim.score(state), rows, objective_current_value=current_value,
            expected_final_levels=expected, evaluation=dict(evaluation_route_count=len(roots),
                evaluation_method="compact_native_value_actor",
                evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3)))

    @staticmethod
    def objective_current_value(state):
        return 6 + sim.score(state)

    def event_values(self, state, actions, preset=None, *, decision_context=None, routes=None):
        """Enumerate event effects, then value the next trained decision roots.

        Event candidate IDs never enter the frozen direct-Q network. Identical
        projected afterstates share one estimate. Outcome probabilities and the
        two possible bound support roles are exact; only forced future draws
        use the recorded common random samples.
        """
        started = perf_counter()
        context = decision_context or {}
        samples = int(context.get("samples", EVENT_VALUE_SAMPLES))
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
            if action.kind == "SKIP_EVENT":
                outcomes = ((1, 1, 0, "none", "none"),)
            else:
                outcomes = sim.EVENT_DATA[state.eventId][2][action.index][1]
            for n, d, delta, rarity, scope in outcomes:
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
                next_state = sim.advance_to_decision(after, Random(sample_seed)).state
                if next_state.phase == "END":
                    observations.append((None, sim.score(next_state) - sim.score(state)))
                else:
                    roots.setdefault(next_state, legal_actions(next_state))
                    observations.append((next_state, sim.score(next_state) - sim.score(state)))

        root_values = {}
        preset = self.preset(preset)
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

        state = self.state(state)
    def _decide_pure(self, state, actions, preset, *, decision_context, routes):
        physical = actions
        if state.phase == "SHOP":
            # The potential core scores one drink per (role, price) in simulator order.
            # Multiple shelf slots may execute that action; the first matching slot wins.
            slots = {}
            for action in physical:
                slots.setdefault(replace(action, key=""), action)
            actions = tuple(action for action in legal_actions(state) if action in slots)
        event = decision_context.get("kind") == "event"
        if event:
            forecasts, evaluation = self.event_values(state, actions, preset, decision_context=decision_context, routes=routes)
            preferences = forecasts
        elif routes:
            forecasts, preferences = np.average([self._pure_scores(route, actions, preset) for route, _ in routes],
                                                axis=0, weights=[float(p) for _, p in routes])
            evaluation = dict(evaluation_route_count=len(routes))
        else:
            forecasts, preferences = self._pure_scores(state, actions, preset)
            evaluation = {}
        index = select_last_best(preferences) if event else int(np.argmax(preferences))
        selected = slots[actions[index]] if state.phase == "SHOP" else actions[index]
        current_value = self.objective_current_value(state)


__all__ = ["ValueModel", "PublicState", "Action", "Preset", "sim", "replace", "legal_actions"]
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
        return Decision(chosen, sim.score(state), tuple(values), objective_current_value=current_value,
            tie_break="last_ui_index" if event else "first_action_index", evaluation=evaluation)
