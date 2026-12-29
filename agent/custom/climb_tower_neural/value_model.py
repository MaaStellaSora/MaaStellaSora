"""Evaluate all executable options together for each possible route."""
from __future__ import annotations

import json
from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .joint._actor import Actor, Forecast
from .joint._features import EQUAL
from .joint.adjustment import effective_potentials
from .joint.inputs import encode_facts, encode_options
from .joint.orders import action_plans
from .paths import MODULE_ROOT
from .scoring import DEFAULT_CONCERTO_WEIGHT, ActionScore, Decision

if TYPE_CHECKING:
    from .joint.runtime import JointRuntime
    from .joint.shelf import PreparedShop


class ValueModel:
    def __init__(self, *, joint: JointRuntime):
        self.joint = joint
        self.concerto_weight = DEFAULT_CONCERTO_WEIGHT
        selection = json.loads((MODULE_ROOT / "model.json").read_text(encoding="utf-8-sig"))
        self.model_id = selection["model_id"]
        self.actor = Actor.load(MODULE_ROOT / selection["checkpoint"])

    def _returns(self, roots, options, weight) -> Forecast:
        """Routes share the same held cards and concerto slots. Only future gains vary."""
        forecasts = [self.actor.read(encode_facts(root, belief, len(options), weight), options)
                     for root, belief, _ in roots]
        if len(forecasts) == 1:
            return forecasts[0]
        masses = [mass for _, _, mass in roots]
        return replace(forecasts[0],
                       points=np.average([f.points for f in forecasts], axis=0, weights=masses).astype(np.float32),
                       levels=np.average([f.levels for f in forecasts], axis=0, weights=masses).astype(np.float32))

    def decide(self, state, actions, *, routes=None, shop_menu: PreparedShop | None = None):
        if shop_menu is not None:
            state, actions = shop_menu.state, shop_menu.actions
        started = perf_counter()
        roots = self.joint.prepare_scoring(state, routes, shop_menu=shop_menu)
        root = roots[0][0]
        issues = []
        if None in root.notes:
            issues.append("note_inventory_incomplete")
        if roots[0][1] is None:
            issues.append("note_history_incomplete")
        if shop_menu is not None and not shop_menu.shelf.completeness.fields_complete:
            issues.append("shop_note_fields_incomplete")

        weight = np.float32(self.concerto_weight)
        plans = tuple(action_plans(root, actions, weight))
        forecast = self._returns(roots, encode_options(root, plans), weight)
        # The network predicts gains relative to settling the current inventory now.
        ordinary = effective_potentials(state) + forecast.moved
        current = ordinary + self.concerto_weight * int(forecast.settled.sum())
        points, levels = forecast.points, forecast.levels
        # Both outputs already include immediate gains, including the basket.
        gains = levels.sum(axis=1)
        values = points + weight * gains
        best = int((values >= values.max() - EQUAL).argmax())
        rows = tuple(ActionScore(action, float(value), current + float(value), float(point), float(gain), purchases)
                     for (action, purchases), value, point, gain in zip(plans, values, points, gains))
        expected = ordinary + rows[best].ordinary_return, tuple((forecast.settled + levels[best]).tolist())
        return Decision(rows[best], ordinary, rows, expected, model_id=self.model_id,
                        concerto_weight=self.concerto_weight, input_issues=tuple(issues),
                        evaluation=dict(evaluation_route_count=len(roots), evaluation_method="one_network",
                                        evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3)))
