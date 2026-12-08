"""FP32 NumPy inference for the v2 value model and its final-shop policy."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .features import FEATURE_DIM, FEATURE_VERSION, TARGET_SCALE
from ._projection import PublicProjector
from ._tail_projection import tail_domain, tail_features

MODEL_VERSION = "stella_structured_q_r1"
TAIL_VERSION = "pure_final_shop_action_residual_v1"
ARCHITECTURE = "dango_root_shared_4823042_r6_v1"
CORE_PREFIX = "pure.structured_core.weights."


def silu(x):
    with np.errstate(over="ignore"):
        return x / (np.float32(1) + np.exp(-x))


class QNetwork:
    """Shared potential encoder and the pure policy's final-shop head."""

    def __init__(self, params, metadata):
        self.params = params
        self.metadata = metadata
        self.projector = PublicProjector()
        self.max_coins = int(params["tail_action.max_coins_value"])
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

    def encode_menu(self, rows, *, root_row=None):
        """Return the frozen pure score and intermediate root/action activations."""
        roles, global_, inventory = self.projector.roots(rows[:1] if root_row is None else root_row)
        tokens, projection, offset = self._encode_root(roles, global_)
        projected = self.projector.actions(rows, roles, inventory)
        semantic, after, derived, selected, select, reward, terminal = projected
        own = tokens[0, selected] * select[:, None]
        packet = np.concatenate((semantic, own, after, derived), -1)
        hidden = silu(projection + self._linear("action_projection", packet))
        hidden = silu(self._linear("action_0", hidden))
        hidden = silu(self._linear("action_1", hidden))
        residual = self._linear("action_2", hidden).reshape(-1)
        base_q = (reward / TARGET_SCALE + (~terminal) * (offset + residual)) * TARGET_SCALE
        base_q = np.where(terminal, reward, base_q)
        return dict(q=base_q, reward=reward, terminal=terminal, hidden=hidden,
                    roles=roles, inventory=inventory, tokens=tokens, projection=projection,
                    projected=projected)

    def predict_menu(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """Score raw_public R4 rows from a single menu, preserving their order."""
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected one legal menu [actions, {FEATURE_DIM}]")
        if not len(rows):
            return np.empty(0, np.float32), np.empty(0, np.float32)
        encoded = self.encode_menu(rows)
        base_q = encoded["q"]
        roles, inventory, projected = (encoded[key] for key in ("roles", "inventory", "projected"))
        terminal = encoded["terminal"]
        if not tail_domain(rows[0], self.max_coins):
            return base_q, base_q.copy()
        global_tail, actions = tail_features(rows, roles, inventory, projected, self.projector)
        packet = np.concatenate((np.broadcast_to(global_tail, (len(rows), global_tail.shape[-1])),
                                 actions, base_q[:, None] / TARGET_SCALE), -1)
        hidden = silu(packet @ self.params["tail_action.hidden.weight"].T
                       + self.params["tail_action.hidden.bias"])
        correction = (hidden @ self.params["tail_action.out.weight"].T
                      + self.params["tail_action.out.bias"]).reshape(-1)
        actor_q = np.where(terminal, base_q, base_q + correction)
        return base_q, actor_q

    def checksum(self) -> str:
        digest = hashlib.sha256()
        for key in sorted(self.params):
            value = self.params[key]
            digest.update(key.encode("ascii"))
            digest.update(str(value.shape).encode("ascii"))
            digest.update(value.astype("<f4", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    @classmethod
    def load(cls, path) -> "QNetwork":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["__metadata__"].item())
            if (metadata["model_version"] != MODEL_VERSION or metadata["feature_version"] != FEATURE_VERSION
                    or metadata["architecture"] != ARCHITECTURE or metadata["tail_version"] != TAIL_VERSION
                    or metadata["target_scale"] != TARGET_SCALE):
                raise ValueError("Unsupported v2 model or feature layout")
            params = {name: data[name] for name in data.files if name != "__metadata__"}
        model = cls(params, metadata)
        if model.checksum() != metadata["parameter_sha256"]:
            raise ValueError("Checkpoint parameter checksum mismatch")
        return model
