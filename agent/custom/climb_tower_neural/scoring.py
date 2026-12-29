"""In-process model scores shared by selection, presentation and recording."""
from dataclasses import dataclass, field

from .critic.environment import Action

DEFAULT_CONCERTO_WEIGHT = 1.0


@dataclass(frozen=True, slots=True)
class ActionScore:
    action: Action
    predicted_value: float
    expected_total: float
    ordinary_return: float
    concerto_return: float
    purchases: tuple[Action, ...] = ()


@dataclass(frozen=True, slots=True)
class Decision:
    selected: ActionScore
    ordinary_score: int
    values: tuple[ActionScore, ...]
    expected_final_levels: tuple[float, tuple[float, ...]]
    tie_break: str = "first_action_index"
    evaluation: dict[str, int | float | str | list[str]] = field(default_factory=dict)
    model_id: str = ""
    concerto_weight: float = DEFAULT_CONCERTO_WEIGHT
    input_issues: tuple[str, ...] = ()

    @property
    def expected_total(self):
        return self.selected.expected_total
