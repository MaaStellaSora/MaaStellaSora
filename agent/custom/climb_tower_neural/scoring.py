"""In-process model scores shared by selection, presentation and recording."""
from dataclasses import dataclass, field

from .critic.environment import Action


@dataclass(frozen=True, slots=True)
class ActionScore:
    action: Action
    predicted_value: float | None
    policy_score: float | None
    expected_total: float | None
    ordinary_return: float | None
    concerto_return: float | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    selected: ActionScore | None
    ordinary_score: int
    values: tuple[ActionScore, ...] = ()
    objective_current_value: float | None = None
    expected_final_levels: tuple[float, float] | None = None
    tie_break: str = "first_action_index"
    evaluation: dict[str, int | float | str | list[str]] = field(default_factory=dict)
    model_id: str = ""
    concerto_weight: float = 0
    effective_concerto_weight: float = 0
    fallback_reason: str | None = None

    @property
    def expected_total(self):
        if self.selected is None:
            return self.objective_current_value
        return self.selected.expected_total
