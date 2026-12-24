"""Direct public-menu valuation by the compact actor."""
from __future__ import annotations

import json
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .critic.environment import sim
from .joint._actor import JointActor
from .joint.inputs import prepare_inputs
from .joint.note_rules import load_rules
from .joint.orders import order_menus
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
        self.actor = JointActor.load(MODULE_ROOT / selection["checkpoint"])

    def _returns(self, roots, actions, preset, weight):
        core = roots[0][0].core
        # Only the network sees the simulator's implicit event close action.
        if core.phase == "EVENT":
            actions = (*actions, sim.Action("SKIP_EVENT", type=core.eventId))
        output = self.actor.predict(prepare_inputs(roots, actions, preset, weight))
        masses = [mass for _, _, mass in roots]
        return tuple(np.average(output[key], axis=0, weights=masses).astype(np.float32)
                     for key in ("delta_u", "delta_l"))

    def decide(self, state, actions, preset, *, routes=None, shop_menu: PreparedShop | None = None):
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
        concerto = int(load_rules().concerto_levels(stock, root.setup).sum())
        current = ordinary + self.concerto_weight * concerto
        options = {}
        for variant, menu, purchases, gain in order_menus(roots, actions, weight):
            potentials, concertos = self._returns(variant, menu, preset, weight)
            concertos += gain
            values = potentials + weight * concertos
            for index, action in enumerate(menu):
                if action.kind == "BUY_NOTE":
                    continue
                # A potential action reserves the best affordable basket without buying it.
                plan = purchases if action.kind in ("RESTOCK", "LEAVE") else ()
                value = float(values[index])
                key = action, plan
                if key not in options or value > options[key].predicted_value:
                    options[key] = ActionScore(action, value, current + value,
                                               float(potentials[index]), float(concertos[index]), plan)

        rows = tuple(options.values())
        chosen = max(rows, key=lambda row: row.predicted_value)
        expected = ordinary + chosen.ordinary_return, concerto + chosen.concerto_return
        return Decision(chosen, score, rows, expected, model_id=self.model_id,
                        concerto_weight=self.concerto_weight, input_issues=tuple(issues),
                        evaluation=dict(evaluation_route_count=len(roots), evaluation_method="compact_native_value_actor",
                                        evaluation_elapsed_ms=round((perf_counter() - started) * 1000, 3)))
