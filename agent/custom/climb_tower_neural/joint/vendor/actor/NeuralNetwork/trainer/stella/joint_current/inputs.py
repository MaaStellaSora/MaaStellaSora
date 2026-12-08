"""Current public roots and full R4 menus for the modular joint critic.

Neural inputs retain every compatible 36-field posterior candidate and its
probability.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import numpy as np

from ........critic import features as pure_features_module
from ........critic.vendor import stella_sim as pure_sim

from ..note_rules import COMMON_NOTE_IDS, NOTE_INDEX, TOWER_ELEMENTS, highest_concerto_levels, load_rules
from .note_belief import PublicNoteBelief
from .note_kernel import BATTLE_FLOORS, pools_for
from .world import JointRoot, event_branches
from .world_aux import purchase_slot


ACTION_KINDS = (*pure_features_module.KINDS, "BUY_NOTE")
PHASES = pure_features_module.PHASES
RETURNS = pure_features_module.RETURNS
# The checkpoint rotates this fixed axis so the active tower is first.
TOWER_ORDER = ("light_earth", "water_wind", "fire_dark")
CONTROL_DIM = len(PHASES) + len(RETURNS) + 22 + 14
WALLET_CONTROL_INDEX = len(PHASES) + len(RETURNS) + 3
WALLET_CONTROL_SCALE = 2000
_ACTION_PAD = (0, -1, -1, -1, 0, -1, 0, 0)
EVENT_AUX_DIM = 3


def canonical_note_ids(tower: str) -> tuple[int, ...]:
    offset = TOWER_ORDER.index(tower)
    towers = TOWER_ORDER[offset:] + TOWER_ORDER[:offset]
    return COMMON_NOTE_IDS + tuple(note for name in towers for note in TOWER_ELEMENTS[name])


def potential_action_key(state, action):
    """Effect identity including price and the complete ordered swap-removal."""
    kind = action.kind
    if kind not in pure_features_module.KINDS:
        return None
    if kind == "SELECT":
        new, role, quality, target, old, shown, pool_index = state.offer[action.index - 1]
        remainder = ()
        if new:
            pool = list(state.pools[2 * (role - 1) + quality - 1])
            pool[pool_index - 1] = pool[-1]
            pool.pop()
            remainder = tuple(pool)
        return kind, action.price, bool(new), role, quality, target, old, shown, remainder
    if kind == "BUY":
        return kind, action.type, action.price
    if kind in ("EVENT_OPTION", "SKIP_EVENT"):
        return kind, state.eventId, action.index if kind == "EVENT_OPTION" else 0, action.price
    return kind, action.price


@dataclass(frozen=True)
class StateBatch:
    notes: np.ndarray                 # [B,13], untruncated stock; missing entries store 0
    note_known: np.ndarray            # [B,13], known 0 and unknown are different
    drop_mask: np.ndarray             # [B,13], static current D
    concertos: np.ndarray             # [B,6,5,13], complete per-level per-type needs
    concerto_present: np.ndarray      # [B,6], fixed held bindings, duplicates retained
    goods: np.ndarray                 # [B,8,5]: kind,note,qty,base quote,actual quote
    good_mask: np.ndarray             # [B,8], currently available goods
    menu: np.ndarray                  # [B,5,3]: present,option ID,enabled
    control: np.ndarray               # [B,CONTROL_DIM], public resources/route one-hots
    posterior_candidates: np.ndarray  # [B,K,36], EVERY jointly compatible candidate
    posterior_weights: np.ndarray     # [B,K], posterior mass, not an independent sample
    posterior_candidate_mask: np.ndarray  # [B,K], candidate padding

    @property
    def wallet(self):
        return self.control[:, WALLET_CONTROL_INDEX] * WALLET_CONTROL_SCALE

@dataclass(frozen=True)
class ActionBatch:
    raw: np.ndarray                   # [B,J,8], kind/card/good/option/quote/note/gain/spend
    runtime_aux: np.ndarray           # [B,J,3], E[random gain], E[coin delta], random flag
    legal_mask: np.ndarray            # [B,J], complete semantic legal set

@dataclass(frozen=True)
class EncodedRoot:
    state: StateBatch
    actions: ActionBatch
    sim_actions: tuple[pure_sim.Action, ...]
    public_state: JointRoot


def _control(state, belief):
    core = state.core
    out = [float(core.phase == phase) for phase in PHASES]
    out += [float(core.shopReturnPhase == phase) for phase in RETURNS]
    out += [core.node / 46, core.floor / 20, core.shopOrdinal / 4,
            core.coins / WALLET_CONTROL_SCALE, np.sign(core.coins) * np.log1p(abs(core.coins)) / 10,
            float(core.freeEnhance), core.paidIndex / 6, core.restocks / 2,
            float(core.firstInitial), float(core.P), float(core.Q), core.h / 10,
            core.k / 4, core.eventId != 0,
            float(core.source is not None and core.source.returnPhase == "SHOP"),
            float(core.source is not None and core.source.returnPhase == "END"),
            float(core.source is not None and core.source.rerollAllowed),
            float(state.shelf_cause == "RESTOCK"), state.shelf_generation / 6,
            float(state.event_menu_complete),
            0., 0.]   # Keep the missing counter and presence channels for 10502.
    out += [float(floor in belief.completed_battles) for floor in BATTLE_FLOORS]
    return out


def _good_slot(state, action):
    sid = purchase_slot(action)
    return next(index for index, good in enumerate(state.full_stock) if good.sid == sid)


def _event_branches(state, action):
    if action.kind != "EVENT_OPTION":
        return ()
    if state.core.eventId in (114, 115, 116) and action.index != state.core.eventId * 100 + 3:
        return ()
    # This is the current world's public branch table, never a sampled outcome.
    return event_branches(state.core.eventId, action.index)


def _event_numbers(branches):
    """Exact deterministic component plus explicitly random public effects."""
    if not branches:
        return 0, 0, 0, (0.,) * EVENT_AUX_DIM
    transfers = {(row["specified_note"], row["specified_count"]) for row in branches}
    note, count = next(iter(transfers)) if len(transfers) == 1 else (0, 0)
    random_gain = sum(float(row["p"]) * row["random_note_count"] for row in branches)
    spend = max(row["note_payment"] for row in branches)
    coin = sum(float(row["p"]) * row["coin_delta"] for row in branches)
    random = bool(random_gain or spend or len(transfers) != 1)
    return note, count, spend, (random_gain, coin, float(random))


def encode_root(state: JointRoot, *, belief: PublicNoteBelief,
                actions: tuple[pure_sim.Action, ...]) -> EncodedRoot:
    """Encode the executable menu and the posterior already prepared for this route."""
    ids = canonical_note_ids(state.setup.tower)
    coordinates = {note: index for index, note in enumerate(ids)}
    pools = pools_for(state.setup)
    # Current executor identities are retained, including identical goods at
    # different Sids. The pure prior is still matched by transition semantics.
    public_notes = tuple(state.notes[NOTE_INDEX[note]] for note in ids)
    notes = tuple(0 if value is None else value for value in public_notes)
    concertos, _levels, present = load_rules().concerto_requirements(state.setup.main_disc_ids, ids)
    goods = [[0, -1, 0, 0, 0] for _ in range(8)]
    good_mask = [False] * 8
    for index, good in enumerate(state.full_stock):
        goods[index] = [3 if good.type == "note" else good.role,
                        coordinates[good.note_id] if good.type == "note" else -1,
                        good.quantity, good.base_price, good.price]
        good_mask[index] = not good.purchased
    menu = [[0, 0, 0] for _ in range(5)]
    enabled = {action.index if action.kind == "EVENT_OPTION" else 0 for action in actions
               if action.kind in ("EVENT_OPTION", "SKIP_EVENT")}
    for index, option in enumerate(state.core.eventOptions):
        menu[index] = [1, option, option in enabled]
    table = belief.candidate_table()
    candidates = np.asarray(table["values"], dtype=np.int64).reshape(1, -1, 36)
    order = np.asarray([NOTE_INDEX[note] for note in ids])
    candidates = np.concatenate((candidates[..., :10], candidates[..., 10:23][..., order],
                                 candidates[..., 23:36][..., order]), -1)
    candidate_weights = np.asarray([table["weights"]], dtype=np.float64)
    typed = StateBatch(
        notes=np.asarray([notes], dtype=np.int64),
        note_known=np.asarray([[value is not None for value in public_notes]]),
        drop_mask=np.asarray([[NOTE_INDEX[note] in pools.D for note in ids]]),
        concertos=np.asarray(concertos, dtype=np.int64)[None],
        concerto_present=np.asarray([present]),
        goods=np.asarray([goods], dtype=np.int64),
        good_mask=np.asarray([good_mask]),
        menu=np.asarray([menu], dtype=np.int64),
        control=np.asarray([_control(state, belief)], dtype=np.float32),
        posterior_candidates=candidates, posterior_weights=candidate_weights,
        posterior_candidate_mask=np.ones_like(candidate_weights, dtype=bool))
    rows, auxiliaries = [], []
    for action in actions:
        card = action.index - 1 if action.kind == "SELECT" else -1
        good = _good_slot(state, action) if action.kind in ("BUY", "BUY_NOTE") else -1
        option = action.index if action.kind == "EVENT_OPTION" else 0 if action.kind == "SKIP_EVENT" else -1
        note, gain, spend, aux = _event_numbers(_event_branches(state, action))
        if action.kind == "BUY_NOTE":
            item = state.full_stock[good]
            note, gain = item.note_id, item.quantity
        rows.append((ACTION_KINDS.index(action.kind), card, good, option, action.price,
                     coordinates[note] if note else -1, gain, spend))
        auxiliaries.append(aux)
    action_batch = ActionBatch(np.asarray(rows, dtype=np.int64).reshape(1, len(rows), 8),
        np.asarray(auxiliaries, dtype=np.float32).reshape(1, len(rows), EVENT_AUX_DIM),
        np.ones((1, len(rows)), dtype=bool))
    return EncodedRoot(typed, action_batch, actions, state)


_POSTERIOR_FIELDS = ("posterior_candidates", "posterior_weights", "posterior_candidate_mask")


def _batch_padded_rows(rows, width, *, fill=0):
    if all(value.shape[1] == width for value in rows):
        return rows[0] if len(rows) == 1 else np.concatenate(rows)
    first = rows[0]
    padded = np.empty((len(rows), width, *first.shape[2:]), dtype=first.dtype)
    padded[...] = fill
    for target, value in zip(padded, rows):
        target[:value.shape[1]] = value[0]
    return padded


def batch_roots(roots):
    roots = tuple(roots)
    if len(roots) == 1 and len(roots[0].sim_actions):
        return roots[0].state, roots[0].actions
    width = max(1, max(len(root.sim_actions) for root in roots))
    candidates = max(root.state.posterior_candidates.shape[1] for root in roots)
    values = {}
    for field in fields(StateBatch):
        rows = [getattr(root.state, field.name) for root in roots]
        if field.name in _POSTERIOR_FIELDS:
            values[field.name] = _batch_padded_rows(rows, candidates)
        else:
            values[field.name] = np.concatenate(rows)
    actions = [root.actions for root in roots]
    raw = _batch_padded_rows([action.raw for action in actions], width, fill=_ACTION_PAD)
    aux = _batch_padded_rows([action.runtime_aux for action in actions], width)
    mask = _batch_padded_rows([action.legal_mask for action in actions], width)
    return StateBatch(**values), ActionBatch(raw, aux, mask)


def _advance_can_drop_notes(state):
    for kind, _floor, _value in pure_sim.ROUTE[state.node - 1:]:
        if kind == "BATTLE":
            return True
        if kind in ("DRAW", "EVENT", "SHOP"):
            return False
    return False


def _joint_immediate(state, actions, potential, unknown_drop, terminal, available_levels):
    mask = actions.legal_mask
    unknown = (unknown_drop | actions.runtime_aux[..., 2].astype(bool)
               | ~state.note_known.all(-1, keepdims=True))
    raw = actions.raw
    note, gain = raw[..., 5], raw[..., 6]
    delta = np.zeros(mask.shape, dtype=np.float32)
    delta[mask & unknown] = np.nan
    rows, columns = np.nonzero(mask & ~unknown & (note >= 0) & (gain != 0))
    if rows.size:
        stock = state.notes[rows]
        requirements = state.concertos[rows]
        levels = available_levels[rows]

        def total():
            return highest_concerto_levels(stock, requirements, levels).sum(-1)

        before = total()
        stock[np.arange(rows.size), note[rows, columns]] += gain[rows, columns]
        delta[rows, columns] = total() - before
    spend = raw[..., 7]
    unchanged = (gain == 0) & (spend == 0) & ~actions.runtime_aux[..., 2].astype(bool)
    delta[terminal & unchanged & mask] = 0.
    return np.stack((potential, delta), -1), terminal & mask


def joint_immediate_components(roots, state, actions, pure_states):
    mask = actions.legal_mask
    potential = np.zeros(tuple(mask.shape), dtype=np.float32)
    unknown_drop = np.zeros(tuple(mask.shape), dtype=bool)
    terminal = np.zeros(tuple(mask.shape), dtype=bool)
    for row, (root, public) in enumerate(zip(roots, pure_states)):
        can_drop = None
        for column, action in enumerate(root.sim_actions):
            return_phase, advances = None, False
            if action.kind == "SELECT":
                offer = public.offer[action.index - 1]
                potential[row, column] = min(offer[3], offer[5]) - min(offer[3], offer[4])
                return_phase = public.source.returnPhase
                advances = return_phase == "ADVANCE"
            elif action.kind == "LEAVE":
                return_phase = public.shopReturnPhase
                advances = return_phase == "ADVANCE"
            elif action.kind in ("ADVANCE", "CONFIRM_CORE", "SKIP_EVENT"):
                return_phase, advances = "ADVANCE", True
            elif action.kind == "EVENT_OPTION":
                branches = _event_branches(root.public_state, action)
                advances = any(branch["rarity"] == "none" for branch in branches)
            if advances:
                if can_drop is None:
                    can_drop = _advance_can_drop_notes(public)
                unknown_drop[row, column] = can_drop
            terminal[row, column] = return_phase == "END" or (
                return_phase == "ADVANCE" and public.node > len(pure_sim.ROUTE))
    available_levels = np.stack([load_rules().concerto_requirements(
        root.public_state.setup.main_disc_ids)[1] for root in roots])
    return _joint_immediate(state, actions, potential, unknown_drop, terminal, available_levels)


def collate_joint_roots(roots, *, pure_rows, pure_actions):
    """Batch the deployment menus and preserve full public posterior tables."""
    roots = tuple(roots)
    joint_state, joint_actions = batch_roots(roots)
    states = tuple(root.public_state.core for root in roots)
    raw, valid = pure_rows
    pure_features = {"raw_public": raw, "mask": valid}
    indices = np.full(joint_actions.legal_mask.shape, -1, dtype=np.int64)
    for row, (root, state, actions) in enumerate(zip(roots, states, pure_actions)):
        effects = {action: potential_action_key(state, action) for action in actions}
        lookup = {effects[action]: index for index, action in enumerate(actions)}
        for column, action in enumerate(root.sim_actions):
            effect = effects[action] if action in effects else potential_action_key(state, action)
            index = lookup.get(effect, -1)
            indices[row, column] = index
    immediate, terminal = joint_immediate_components(roots, joint_state, joint_actions, pure_states=states)
    weight = np.asarray([root.public_state.concerto_weight for root in roots], dtype=np.float32)
    return {"pure_features": pure_features, "joint_state": joint_state, "joint_actions": joint_actions,
            "joint_to_pure": indices, "concerto_weight": weight,
            "joint_immediate": immediate, "joint_terminal": terminal,
            "mask": joint_actions.legal_mask, "roots": roots}
