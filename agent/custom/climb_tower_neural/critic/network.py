"""Shared potential features for the compact actor."""
import numpy as np

from .features import TARGET_SCALE
from ._projection import PublicProjector

CORE_PREFIX = "readout.pure.structured_core.weights."


def silu(x):
    with np.errstate(over="ignore"):
        return x / (np.float32(1) + np.exp(-x))


class PotentialEncoder:
    def __init__(self, params):
        self.params = params
        self.projector = PublicProjector()
        for value in params.values():
            value.flags.writeable = False

    def _linear(self, name, x):
        return x @ self.params[CORE_PREFIX + name + "_W"] + self.params[CORE_PREFIX + name + "_b"]

    def _encode_root(self, roles, global_):
        role = silu(self._linear("role_0", roles))
        role = silu(self._linear("role_1", role))
        tokens = np.concatenate((roles, role), -1)
        encoded_global = silu(self._linear("global_0", global_))
        encoded_global = silu(self._linear("global_1", encoded_global))
        context = np.concatenate((global_, encoded_global, tokens.reshape(1, -1)), -1)
        context = silu(self._linear("context_0", context))
        context = silu(self._linear("context_1", context))
        norm = context / np.sqrt(np.mean(context * context, -1, keepdims=True) + np.float32(1e-6))
        norm = norm * self.params[CORE_PREFIX + "residual_gamma"]
        context = context + self._linear("residual_0_1", silu(self._linear("residual_0_0", norm))) / np.float32(np.sqrt(2))
        packet = np.concatenate((context, global_, roles.reshape(1, -1)), -1)
        projection = self._linear("root_projection", packet)
        offset = self._linear("offset_1", silu(self._linear("offset_0", packet))).reshape(-1)
        return tokens, projection, offset

    def encode_menu(self, rows):
        """Encode the potential prior and shared root/action activations."""
        roles, global_, inventory = self.projector.roots(rows[:1])
        tokens, projection, offset = self._encode_root(roles, global_)
        semantic, after, derived, selected, select, reward, terminal = self.projector.actions(rows, roles, inventory)
        own = tokens[0, selected] * select[:, None]
        packet = np.concatenate((semantic, own, after, derived), -1)
        hidden = silu(projection + self._linear("action_projection", packet))
        hidden = silu(self._linear("action_0", hidden))
        hidden = silu(self._linear("action_1", hidden))
        residual = self._linear("action_2", hidden).reshape(-1)
        base_q = (reward / TARGET_SCALE + (~terminal) * (offset + residual)) * TARGET_SCALE
        base_q = np.where(terminal, reward, base_q)
        return dict(q=base_q, reward=reward, hidden=hidden, roles=roles, tokens=tokens, projection=projection)
