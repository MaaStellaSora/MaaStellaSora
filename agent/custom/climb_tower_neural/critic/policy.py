"""Unrestricted greedy public Q policy, with batched legal-action inference."""
from __future__ import annotations

from .environment import PublicState, legal_actions
from .features import encode_actions
from .network import QNetwork


class QPolicy:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path):
        return cls(QNetwork.load(path))

    def scores(self, state, actions=None, preset=None):
        """Return the value forecast and the policy preference for one menu."""
        if not isinstance(state, PublicState):
            raise TypeError("Only public states may enter a policy")
        actions = legal_actions(state) if actions is None else tuple(actions)
        return self.model.predict_menu(encode_actions(state, actions, preset))

    def values(self, state, actions=None, preset=None):
        forecasts, _ = self.scores(state, actions, preset)
        return forecasts
