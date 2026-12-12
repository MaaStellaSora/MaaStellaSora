"""NumPy inference for the compact joint policy."""
import numpy as np

from ..critic.network import QNetwork, silu
from ._encoder import encode_public, linear
from ._readout import base_readout


class JointActor:
    """Score one public menu with native remaining potential/concerto values."""

    def __init__(self, weights):
        self.weights = weights
        # Both scoring paths share these tensors from the same checkpoint.
        self.pure_core = QNetwork({
            name.removeprefix("readout."): value for name, value in weights.items()
            if name.startswith(("readout.pure.", "tail_action."))
        })

    @classmethod
    def load(cls, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as data:
            return cls(dict(data))

    def predict(self, inputs):
        w = self.weights
        state, action = encode_public(w, inputs)
        out = base_readout(w, inputs, state, action, core=self.pure_core)
        weight = np.asarray(inputs["concerto_weight"], np.float32).reshape(-1, 1)
        root = np.concatenate((state, out["pure_global"], weight / np.float32(10)), -1)
        hidden = silu(linear(root, w, "native_state_value.hidden"))
        remaining = linear(hidden, w, "native_state_value.out")
        known = inputs["joint_terminal"][..., None] & out["immediate_known"]
        delta_u = np.where(known[..., 0], out["delta_u"], out["delta_u"] + remaining[:, :1])
        delta_l = np.where(known[..., 1], out["delta_l"], out["delta_l"] + remaining[:, 1:])
        q = delta_u + weight * delta_l
        return {"q": q, "delta_u": delta_u, "delta_l": delta_l}
