"""FP32 public relations encoder for the compact joint policy."""
import numpy as np

from ..critic.network import silu
from ..critic.vendor import stella_sim as sim
from ..note_catalog import NOTE_PURCHASE_LIMIT


_OPTIONS = np.asarray((0, *sorted({oid for data in sim.EVENT_DATA.values() for oid in data[2] if oid})))
_SCALE = np.asarray((4, 20, 20, 20, 20, 4, 4, 1, 1, 1, *([32] * 26)), np.float32)


def linear(x, w, prefix, *, bias=True):
    matrix = w[prefix + ".weight"]
    # Flatten roots/tokens and tile output channels. The shipped Windows BLAS
    # has a large thread-launch cost for these short, wide matrices; small
    # GEMMs avoid that cost without changing process-wide thread settings.
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty((flat.shape[0], matrix.shape[0]), dtype=np.float32)
    tile = 128
    for start in range(0, matrix.shape[0], tile):
        out[:, start:start + tile] = flat @ matrix[start:start + tile].T
    out = out.reshape(*x.shape[:-1], matrix.shape[0])
    return out + w[prefix + ".bias"] if bias else out


def layer_norm(x, w, prefix):
    mean = x.mean(-1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(-1, keepdims=True)
    return centered / np.sqrt(variance + np.float32(1e-5)) * w[prefix + ".weight"] + w[prefix + ".bias"]


def _mlp(x, w, prefix):
    return linear(silu(linear(x, w, prefix + ".0")), w, prefix + ".2")


def cross_attention(query, memory, w, prefix, *, heads, log_prior=None):
    """Attend to the memory and apply the projected residual."""
    batch, count, width = query.shape
    depth = width // heads
    q = linear(layer_norm(query, w, prefix + ".query_norm"), w, prefix + ".query")
    q = q.reshape(batch, count, heads, depth).transpose(0, 2, 1, 3)
    kv = linear(layer_norm(memory, w, prefix + ".memory_norm"), w, prefix + ".kv")
    kv = kv.reshape(batch, memory.shape[1], 2, heads, depth)
    k, v = (kv[:, :, index].transpose(0, 2, 1, 3) for index in (0, 1))
    score = (q @ k.swapaxes(-1, -2)) / np.float32(np.sqrt(depth))
    if log_prior is not None:
        score += log_prior[:, None, None]
    attention = np.exp(score - score.max(-1, keepdims=True))
    attention /= attention.sum(-1, keepdims=True)
    attended = (attention @ v).transpose(0, 2, 1, 3).reshape(batch, count, width)
    return query + linear(attended, w, prefix + ".out")


def _cross(query, memory, live, prior, w, prefix):
    query = cross_attention(query, memory, w, prefix, heads=6, log_prior=np.where(live, prior, -np.inf))
    ff = linear(layer_norm(query, w, prefix + ".ff.0"), w, prefix + ".ff.1")
    return query + linear(silu(ff), w, prefix + ".ff.3")


def _options(value):
    matches = value[..., None] == _OPTIONS
    return np.where(matches.any(-1), matches.argmax(-1) + 1, 0)


def encode_public(weights, inputs):
    """Return state [B,192] and complete legal-menu action [B,A,192]."""
    w = weights
    prefix = "public_encoder."
    state, actions = inputs["joint_state"], inputs["joint_actions"]
    f = lambda x: np.asarray(x, dtype=np.float32)
    embed = lambda name: w[prefix + name + ".weight"]
    mlp = lambda x, name: _mlp(f(x), w, prefix + name)
    stock, known = f(state.notes), state.note_known
    batch = stock.shape[0]
    required = state.concertos > 0
    note_code = np.broadcast_to(embed("note_embedding"), (batch, 13, 32))
    token = embed("token_type")
    numbers = np.stack((stock / 64, np.log1p(stock) / 8, f(known), f(state.drop_mask),
                        f(required.any((1, 2))), stock / np.maximum(stock.sum(-1, keepdims=True), 1),
                        f(stock >= NOTE_PURCHASE_LIMIT)), -1)
    notes = mlp(np.concatenate((note_code, numbers), -1), "note_input") + token[0]
    thresholds = f(state.concertos).swapaxes(-1, -2)
    need = required.any(-2)
    bind = np.broadcast_to(embed("binding_embedding"), (batch, 6, 16))
    held = np.broadcast_to(stock[:, None], (batch, 6, 13))
    held_known = np.broadcast_to(known[:, None], (batch, 6, 13))
    lower = ((held[..., None] >= thresholds) & held_known[..., None]) | (thresholds == 0)
    upper = (held[..., None] >= thresholds) | ~held_known[..., None] | (thresholds == 0)
    edge = np.concatenate((np.broadcast_to(note_code[:, None], (batch, 6, 13, 32)),
                           np.broadcast_to(bind[:, :, None], (batch, 6, 13, 16)), thresholds / 64,
                           held[..., None] / 64, f(held_known[..., None]), f(need[..., None]),
                           np.maximum(thresholds - held[..., None], 0) / 64,
                           (held[..., None] - thresholds) / 64, f(lower)), -1)
    edges = (mlp(edge, "need_input") + token[1]) * need[..., None]
    demand_packet = np.concatenate((f(state.concertos).reshape(batch, 6, -1) / 64,
                                    held / 64, f(held_known), f(lower.all(-2)), f(upper.all(-2)), bind), -1)
    demands = (mlp(demand_packet, "demand_input") + token[2]) * state.concerto_present[..., None]
    kind, note, quantity, base_price, price = np.moveaxis(state.goods, -1, 0)
    wallet = state.wallet
    good_numbers = np.stack((f(quantity) / 16, np.log1p(f(quantity)) / 8, f(base_price) / 1000,
                             f(price) / 1000, (wallet[:, None] - price) / 1000,
                             f(wallet[:, None] >= price), f(state.good_mask)), -1)
    good_code = embed("note_embedding")[np.maximum(note, 0)] * (note >= 0)[..., None]
    goods = (mlp(np.concatenate((good_code, np.eye(4, dtype=np.float32)[kind], good_numbers), -1),
                 "good_input") + token[3]) * state.good_mask[..., None]
    option = embed("option_embedding")[_options(state.menu[..., 1])]
    menu = mlp(np.concatenate((option, f(state.menu[..., (0, 2)])), -1), "menu_input") + token[4]
    control = mlp(f(state.control), "control_input")[:, None] + token[5]
    posterior = mlp(f(state.posterior_candidates) / _SCALE, "posterior_input") + token[6]
    context = np.concatenate((goods, menu, control, posterior), 1)
    context_live = np.concatenate((state.good_mask, state.menu[..., 0].astype(bool),
                                   np.ones((batch, 1), bool), state.posterior_candidate_mask), 1)
    posterior_prior = np.log(np.maximum(state.posterior_weights, np.finfo(state.posterior_weights.dtype).tiny))
    context_width = goods.shape[1] + menu.shape[1] + control.shape[1]
    context_prior = np.concatenate((np.zeros((batch, context_width), np.float32), f(posterior_prior)), 1)
    flat_edges = edges.reshape(batch, -1, edges.shape[-1])
    edge_live = need.reshape(batch, -1)
    note_width, demand_width, edge_width = notes.shape[1], demands.shape[1], flat_edges.shape[1]
    demand_prior = np.pad(context_prior, ((0, 0), (note_width + edge_width, 0)))
    note_prior = np.pad(context_prior, ((0, 0), (demand_width + edge_width, 0)))
    for index in range(2):
        memory = np.concatenate((notes, flat_edges, context), 1)
        live = np.concatenate((np.ones_like(known), edge_live, context_live), 1)
        demands = _cross(demands, memory, live, demand_prior,
                         w, prefix + f"demand_blocks.{index}") * state.concerto_present[..., None]
        memory = np.concatenate((demands, flat_edges, context), 1)
        live = np.concatenate((state.concerto_present, edge_live, context_live), 1)
        notes = _cross(notes, memory, live, note_prior, w, prefix + f"note_blocks.{index}")
    memory = np.concatenate((notes, demands, flat_edges, context), 1)
    live = np.concatenate((np.ones_like(known), state.concerto_present, edge_live, context_live), 1)
    prior = np.pad(context_prior, ((0, 0), (note_width + demand_width + edge_width, 0)))
    mass = np.exp(prior) * live
    pooled = (memory * mass[..., None]).sum(1) / mass.sum(1, keepdims=True)
    pooled = layer_norm(pooled, w, prefix + "state_norm")
    kind, card, good, option, quote, note, gain, spend = np.moveaxis(actions.raw, -1, 0)
    legal, aux = actions.legal_mask, f(actions.runtime_aux)
    count = legal.shape[1]
    note_code = embed("note_embedding")[np.maximum(note, 0)] * (note >= 0)[..., None]
    option_code = embed("option_embedding")[_options(option)] * (option >= 0)[..., None]
    action_stock = np.broadcast_to(stock[:, None], (batch, count, 13))
    specified = np.eye(13, dtype=np.float32)[np.maximum(note, 0)] * (note >= 0)[..., None] * gain[..., None]
    numbers = np.stack((f(quote) / 1000, (wallet[:, None] - quote) / 1000, f(gain) / 16,
                        f(spend) / 16, aux[..., 0] / 16, aux[..., 1] / 1000, aux[..., 2],
                        f(card >= 0), f(good >= 0), f(quote == 0)), -1)
    packet = np.concatenate((embed("kind_embedding")[kind], note_code, option_code, numbers,
                              action_stock / 64, (action_stock + specified) / 64,
                              f(np.broadcast_to(known[:, None], (batch, count, 13)))), -1)
    query = mlp(f(packet), "action_input")
    chosen_good = goods[np.arange(batch)[:, None], np.maximum(good, 0)]
    query += linear(chosen_good, w, prefix + "good_action", bias=False) * (good >= 0)[..., None]
    for index in range(2):
        query = _cross(query, memory, live, prior, w, prefix + f"action_blocks.{index}")
    action = layer_norm(query, w, prefix + "action_norm") * legal[..., None]
    return pooled.astype(np.float32, copy=False), action.astype(np.float32, copy=False)
