"""Shared medium pure representations and the compact student U/L readout."""
import numpy as np

from ..critic.network import silu
from ._encoder import cross_attention, linear, layer_norm


def _pure_menu(weights, core, features):
    raw, mask = features["raw_public"], features["mask"].astype(bool)
    menus = []
    for rows, legal in zip(raw, mask):
        first = int(legal.argmax())
        encoded = core.encode_menu(rows, root_row=rows[first:first + 1])
        q = np.where(legal, encoded["q"], np.float32(0))
        tokens, roles = encoded["tokens"], encoded["roles"]
        menus.append(dict(q=q, reward=(encoded["reward"] * legal).astype(np.float32, copy=False),
            role=tokens[0, :, roles.shape[-1]:],
            global_=linear(encoded["projection"], weights, "readout.medium_global")[0],
            action=encoded["hidden"]))
    return {key: np.stack([row[key] for row in menus]) for key in menus[0]}


def _cross(actions, memory, w):
    p = "readout.cross"
    actions = cross_attention(actions, memory, w, p, heads=4)
    h = silu(linear(layer_norm(actions, w, p + ".ff.norm"), w, p + ".ff.up"))
    return actions + linear(h, w, p + ".ff.down")


def base_readout(weights, inputs, state, action, *, core):
    """Read joint U/L using the loaded pure core and public state/action encodings."""
    w = weights
    menu = _pure_menu(w, core, inputs["pure_features"])
    index = inputs["joint_to_pure"]
    prior = index >= 0
    batch = np.arange(len(index))[:, None]
    gather = lambda value: value[batch, np.maximum(index, 0)]
    pure_q, reward = gather(menu["q"]), gather(menu["reward"])
    immediate = inputs["joint_immediate"]
    known = np.isfinite(immediate)
    observed = np.where(known, immediate, np.float32(0))
    change = np.where(known[..., 0], observed[..., 0] - reward, np.float32(0))
    u_base = np.where(prior, pure_q + change, observed[..., 0])
    shape = (*index.shape, state.shape[-1])
    packet = np.concatenate((gather(menu["action"]) * prior[..., None],
        np.broadcast_to(menu["global_"][:, None], (*index.shape, menu["global_"].shape[-1])),
        np.broadcast_to(state[:, None], shape), action, prior[..., None].astype(np.float32),
        u_base[..., None], observed, known.astype(np.float32)), -1)
    hidden = silu(linear(packet, w, "readout.joint_input"))
    weight = np.asarray(inputs["concerto_weight"], np.float32).reshape(-1, 1)
    film = linear(silu(linear(weight / np.float32(10), w, "readout.weight_encoder.0")),
                  w, "readout.weight_encoder.2")
    gain, shift = np.split(film, 2, -1)
    hidden = hidden * (np.float32(1) + np.tanh(gain)[:, None]) + shift[:, None]
    memory = np.concatenate((menu["role"], menu["global_"][:, None]), 1)
    hidden = layer_norm(_cross(hidden, memory, w), w, "readout.norm")
    def value_head(name):
        prefix = "readout." + name
        features = silu(linear(hidden, w, prefix + ".hidden"))
        return linear(features, w, prefix + ".out")[..., 0]

    correction = value_head("u_correction")
    residual = value_head("l_residual")
    terminal = inputs["joint_terminal"]
    delta_u = np.where(terminal & known[..., 0], immediate[..., 0], u_base + correction)
    delta_l = np.where(terminal & known[..., 1], immediate[..., 1], observed[..., 1] + residual)
    return dict(delta_u=delta_u, delta_l=delta_l,
                pure_global=menu["global_"], immediate_known=known)
