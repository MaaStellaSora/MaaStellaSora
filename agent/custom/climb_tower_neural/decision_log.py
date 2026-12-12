"""Human-readable terminal forecasts and changes from the previous forecast."""
from __future__ import annotations

from dataclasses import dataclass

from utils.logger import translate
from .critic.environment import sim
from .scoring import Decision


@dataclass(frozen=True, slots=True)
class ForecastState:
    expected_total: float | None
    last_decision: Decision | None


class DecisionOutput:
    """Publish one evaluated menu and keep its forecast continuity."""
    def __init__(self, logger, collector):
        self.logger = logger
        self.collector = collector
        self.reset()

    def reset(self):
        self.expected_total = None
        self.last_decision = None
        self.decision_index = 0

    def snapshot(self):
        return ForecastState(self.expected_total, self.last_decision)

    def restore(self, forecast):
        self.expected_total = forecast.expected_total
        self.last_decision = forecast.last_decision

    def publish(self, state, decision: Decision, labels, pool_snapshot, *, forecast: ForecastState | None = None):
        action = decision.selected.action
        self.logger.debug("[神经网络状态] phase=%s floor=%d coins=%d score=%d H=%s",
                          state.phase, state.floor, state.coins, decision.ordinary_score, state.H)
        baseline = forecast if forecast is not None else self.snapshot()
        previous_total = baseline.expected_total
        if baseline.last_decision and baseline.last_decision.effective_concerto_weight != decision.effective_concerto_weight:
            previous_total = None
        if decision.fallback_reason:
            self.logger.debug("Pure potential scoring for this menu: %s", decision.fallback_reason)
        log_forecast(self.logger, decision, previous_total, labels)
        if forecast is None:
            self.expected_total = decision.expected_total
        self.decision_index += 1
        if self.collector and self.collector.ensure_run():
            record = dict(model_id=decision.model_id, concerto_weight=decision.concerto_weight,
                effective_concerto_weight=decision.effective_concerto_weight, fallback_reason=decision.fallback_reason,
                action_record=sim.to_jsonable(action))
            self.collector.model_decision(record, decision_index=self.decision_index, pool_observation=pool_snapshot())
        if forecast is None:
            self.last_decision = decision


def action_name(action):
    kind = action.kind
    if kind == "SELECT":
        return translate("$agent.custom.action.climb_tower_neural.action_select", index=action.index)
    if kind == "REROLL":
        return translate("$agent.custom.action.climb_tower_neural.action_reroll", price=action.price)
    if kind == "BUY":
        if action.type == 2:
            return translate("$agent.custom.action.climb_tower_neural.action_buy_specified_drink", price=action.price)
        return translate("$agent.custom.action.climb_tower_neural.action_buy_ordinary_drink", price=action.price)
    if kind == "BUY_NOTE":
        return translate("$agent.custom.action.climb_tower_neural.action_buy_note",
                         index=action.index, price=action.price)
    if kind in ("ENHANCE", "FREE_ENHANCE"):
        return translate("$agent.custom.action.climb_tower_neural.action_enhance", price=action.price)
    if kind == "RESTOCK":
        return translate("$agent.custom.action.climb_tower_neural.action_restock", price=action.price)
    if kind == "LEAVE":
        return translate("$agent.custom.action.climb_tower_neural.action_leave")
    if kind == "EVENT_OPTION":
        return translate("$agent.custom.action.climb_tower_neural.action_event_option", index=action.index % 100)
    if kind == "SKIP_EVENT":
        return translate("$agent.custom.action.climb_tower_neural.action_skip_event")
    if kind == "ADVANCE":
        return translate("$agent.custom.action.climb_tower_neural.action_advance")
    return kind


def log_forecast(logger, decision: Decision, previous_total, labels):
    labels = labels or {}
    selected_total = decision.expected_total
    previous_total = selected_total if previous_total is None else previous_total
    options = []
    for row in decision.values:
        if row.expected_total is None or previous_total is None:
            continue
        change = float(row.expected_total - previous_total)
        change += row.policy_score - row.predicted_value
        change = change if abs(change) >= .005 else 0.0
        # MFA trims leading spaces; a transparent arrow keeps the rows aligned.
        marker = "→" if row.action == decision.selected.action else "%{color:transparent}→%"
        label = " ".join((labels[row.action] if row.action in labels else action_name(row.action)).split())
        options.append(rf"  \u000a{marker} {change:+.2f} {label}")
    payload = {"options": "".join(options)}
    if decision.expected_final_levels is not None and decision.effective_concerto_weight != 0:
        payload["ordinary"], payload["concerto"] = decision.expected_final_levels
        key = "$agent.custom.action.climb_tower_neural.joint_decision_forecast"
    elif selected_total is None:
        key = "$agent.custom.action.climb_tower_neural.joint_decision_options"
    else:
        key = "$agent.custom.action.climb_tower_neural.decision_forecast"
        payload["expected_total"] = selected_total
    logger.info(key, payload)
