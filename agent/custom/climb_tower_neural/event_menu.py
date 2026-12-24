"""The observed event menu: its executable options and the recorded decision detail.

The value model scores every executable visible option. Quiz answers use Maa's answer table.
"""
from dataclasses import dataclass

from .critic.environment import Action, sim, wallet_covers
from .event_rules import RULES, note_descriptor
from .scoring import Decision


@dataclass
class EventMenu:
    event_id: int
    option_indices: dict
    visible_options: list

    @classmethod
    def observed(cls, choices, matched):
        event_id, indices = matched
        return cls(event_id, indices, [
            dict(ui_index=index, model_option_id=indices.get(index),
                 evaluation_status="not_evaluated", reason="model_value_not_recorded",
                 predicted_value=None, observations=choice.observations,
                 note_effect=note_descriptor(indices.get(index)))
            for index, choice in enumerate(choices)])

    @property
    def identity(self):
        return self.event_id, tuple(self.option_indices.get(index) for index in range(len(self.visible_options)))

    def executable_actions(self, coins):
        """Exclude options the wallet cannot cover, keeping the visible UI order."""
        definitions = sim.EVENT_DATA[self.event_id][2]
        actions = []
        for row in self.visible_options:
            option = row["model_option_id"]
            cost, outcomes = definitions[option]
            if coins < cost:
                row.update(evaluation_status="unavailable", reason="insufficient_coins")
            elif not wallet_covers(coins, outcomes):
                row.update(reason="model_gap_random_loss")
            else:
                actions.append(Action("EVENT_OPTION", option, cost, self.event_id))
        if not actions:
            raise ValueError(f"事件 {self.event_id} 未找到可执行选项")
        return tuple(actions)

    def mapping(self, model, *, decision_method, selected_ui_index, decision: Decision | None = None):
        values = {row.action.index: row.predicted_value for row in decision.values} if decision else {}
        options = [dict(row) for row in self.visible_options]
        for row in options:
            value = values.get(row["model_option_id"])
            if value is not None:
                row.update(evaluation_status="evaluated", reason="model_inference", predicted_value=value)
        mapping = dict(policy_mode="potential_and_concerto" if model.concerto_weight != 0 else "potential_only",
                       model_id=model.model_id, event_policy_id=RULES["policy"]["id"], decision_method=decision_method,
                       event=self.event_id, option=self.option_indices.get(selected_ui_index),
                       note_effect=options[selected_ui_index].get("note_effect"),
                       selected_ui_index=selected_ui_index, visible_options=options, full_visible_menu=True,
                       tie_break=decision.tie_break if decision else "last_ui_index")
        return dict(mapping, **decision.evaluation) if decision else mapping
