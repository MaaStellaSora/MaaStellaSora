"""Evaluate all executable options together for each possible route."""
from __future__ import annotations

import json
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .critic.environment import sim
from .joint._actor import Actor, EQUAL
from .joint.inputs import encode_facts, encode_options
from .joint.note_rules import load_rules
from .joint.orders import action_plans
from .paths import MODULE_ROOT
from .scoring import ActionScore, Decision

if TYPE_CHECKING:
    from .joint.runtime import JointRuntime
    from .joint.shelf import PreparedShop


class ValueModel:
    def __init__(self, *, joint: JointRuntime):
        self.joint = joint
        self.concerto_weight = 0.0
        selection = json.loads((MODULE_ROOT / "model.json").read_text(encoding="utf-8-sig"))
        self.model_id = selection["model_id"]
        self.actor = Actor.load(MODULE_ROOT / selection["checkpoint"])

    def _returns(self, roots, options, weight):
        """Average the returns, never the selected indices, across possible routes."""
        forecasts = []
        for root, belief, mass in roots:
            facts = encode_facts(root, belief, len(options), weight)
            points, levels = self.actor.read(facts, options)
            # Slots are fixed by the party, even when the floor or lead element is uncertain.
            present = facts["concerto"][:, 0] != 0
            forecasts.append((points, levels[:, present], mass))
        if len(forecasts) == 1:
            return forecasts[0][:2]
        points, levels, masses = zip(*forecasts)
        return (np.average(points, axis=0, weights=masses).astype(np.float32),
                np.average(levels, axis=0, weights=masses).astype(np.float32))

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
        score = sim.score(state)
        ordinary = 6 + score  # Includes the six initial core levels.
        stock = tuple(count or 0 for count in root.notes)
        held = load_rules().concerto_levels(stock, root.setup)
        current = ordinary + self.concerto_weight * int(held.sum())
        plans = tuple(action_plans(root, actions, weight))
        points, levels = self._returns(roots, encode_options(root, plans), weight)
        # Both outputs already include immediate gains, including the basket.
        gains = levels.sum(axis=1)
        values = points + weight * gains
        best = int((values >= values.max() - EQUAL).argmax())
        rows = tuple(ActionScore(action, float(value), current + float(value), float(point), float(gain), purchases)
                     for (action, purchases), value, point, gain in zip(plans, values, points, gains))
        expected = ordinary + rows[best].ordinary_return, tuple((held + levels[best]).tolist())
        return Decision(rows[best], score, rows, expected, model_id=self.model_id,
                        concerto_weight=self.concerto_weight, input_issues=tuple(issues),
                        evaluation=dict(evaluation_route_count=len(roots), evaluation_method="one_network",
                                        evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3)))
