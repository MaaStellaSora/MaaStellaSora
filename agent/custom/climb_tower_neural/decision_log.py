"""Human-readable terminal forecasts and changes from the previous forecast."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from utils.logger import translate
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
        if decision.input_issues:
            self.logger.debug("Joint model input gaps: %s", decision.input_issues)
        log_forecast(self.logger, decision, baseline.expected_total, labels)
        if forecast is None:
            self.expected_total = decision.expected_total
        self.decision_index += 1
        if self.collector and self.collector.recording:
            record = dict(model_id=decision.model_id, concerto_weight=decision.concerto_weight,
                input_issues=decision.input_issues, action_record=asdict(action),
                purchases=[asdict(item) for item in decision.selected.purchases])
            self.collector.model_decision(record, decision_index=self.decision_index, pool_observation=pool_snapshot())
        if forecast is None:
            self.last_decision = decision


def action_name(action):
    """Name an action without a visible label; cards and event options bring their own."""
    kind = action.kind
    if kind == "REROLL":
        return translate("$agent.custom.action.climb_tower_neural.action_reroll", price=action.price)
    if kind == "BUY":
        if action.type == 2:
            return translate("$agent.custom.action.climb_tower_neural.action_buy_specified_drink", price=action.price)
        return translate("$agent.custom.action.climb_tower_neural.action_buy_ordinary_drink", price=action.price)
    if kind == "BUY_NOTE":
        return translate("$agent.custom.action.climb_tower_neural.action_buy_note",
                         index=action.index, price=action.price)
    if kind == "ENHANCE":
        return translate("$agent.custom.action.climb_tower_neural.action_enhance", price=action.price)
    if kind == "RESTOCK":
        return translate("$agent.custom.action.climb_tower_neural.action_restock", price=action.price)
    if kind == "LEAVE":
        return translate("$agent.custom.action.climb_tower_neural.action_leave")
    return kind


def log_forecast(logger, decision: Decision, previous_total, labels):
    labels = labels or {}
    if previous_total is None:
        previous_total = decision.expected_total
    # Show the best plan for each action, including the option to buy nothing.
    best = {}
    for row in decision.values:
        if row.action not in best or row.predicted_value > best[row.action].predicted_value:
            best[row.action] = row

    # The model breaks near ties by menu order, even within one action.
    best[decision.selected.action] = decision.selected

    def name(step):
        return " ".join((labels.get(step) or action_name(step)).split())

    options = []
    for row in best.values():
        change = row.expected_total - previous_total
        change = change if abs(change) >= .005 else 0.0
        # MFA trims leading spaces; a transparent arrow keeps the rows aligned.
        selected = row is decision.selected
        marker = "→" if selected else "%{color:transparent}→%"
        if selected and row.purchases:
            label = " + ".join(name(step) for step in (*row.purchases, row.action))
        elif row.purchases:
            label = translate("$agent.custom.action.climb_tower_neural.action_buy_notes_then", action=name(row.action))
        else:
            label = name(row.action)
        options.append(rf"  \u000a{marker} {change:+.2f} {label}")
    ordinary, levels = decision.expected_final_levels
    rounded = sorted((round(level) for level in levels), reverse=True)
    concerto = "".join(str(min(level, 5)) for level in rounded if level > 0) or "0"
    logger.info("$agent.custom.action.climb_tower_neural.joint_decision_forecast",
                dict(ordinary=ordinary, concerto=concerto, options="".join(options)))
