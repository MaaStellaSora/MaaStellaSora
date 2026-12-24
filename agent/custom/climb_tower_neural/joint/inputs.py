"""Numeric inputs of the joint actor for one visible menu.

Every root of a decision shares the screen: phase, offer, shelf, wallet and menu.
Roots differ only in route position, note posterior and lead element, so actions
are encoded once and state arrays carry a leading root axis B.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from fractions import Fraction
from functools import cache

import numpy as np

from ..critic import features
from ..critic.rules import BATTLE_ROUTE
from ..critic.vendor import stella_sim as sim
from ..event_rules import note_descriptor
from ..note_catalog import note_ids
from .note_belief import PublicNoteBelief
from .note_kernel import pools_for
from .note_rules import COMMON_NOTE_IDS, NOTE_INDEX, TOWER_NOTE_IDS, NoteSetup, highest_concerto_levels, load_rules
from .shelf import ShopGood, purchase_slot


ACTION_KINDS = (*features.KINDS, "BUY_NOTE")
# The checkpoint rotates this fixed axis so the active tower is first.
TOWER_ORDER = ("光土", "水风", "火暗")
WALLET_CONTROL_INDEX = len(features.PHASES) + len(features.RETURNS) + 3
WALLET_CONTROL_SCALE = 2000


@dataclass(frozen=True, slots=True)
class JointRoot:
    """The public facts behind one possible route position."""
    core: sim.PublicState
    notes: tuple[int | None, ...]
    setup: NoteSetup
    full_stock: tuple[ShopGood, ...] = ()
    shelf_generation: int = 0
    shelf_cause: str = ""


@dataclass(frozen=True)
class StateBatch:
    notes: np.ndarray                 # [B,13], untruncated stock
    note_known: np.ndarray            # [B,13], distinguishes a missing count from zero
    drop_mask: np.ndarray             # [B,13], static current D
    concertos: np.ndarray             # [B,6,5,13], complete per-level per-type needs
    concerto_levels: np.ndarray       # [B,6,5], catalogue level of each real row, else 0
    concerto_present: np.ndarray      # [B,6], fixed held bindings, duplicates retained
    goods: np.ndarray                 # [B,8,5]: kind,note,qty,base quote,actual quote
    good_mask: np.ndarray             # [B,8], currently available goods
    menu: np.ndarray                  # [B,5,3]: present,option ID,enabled
    control: np.ndarray               # [B,C], public resources/route one-hots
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


def canonical_note_ids(tower: str) -> tuple[int, ...]:
    offset = TOWER_ORDER.index(tower)
    towers = TOWER_ORDER[offset:] + TOWER_ORDER[:offset]
    return COMMON_NOTE_IDS + tuple(note for name in towers for note in TOWER_NOTE_IDS[name])


def potential_action_key(state, action):
    """Effect identity including price and the complete ordered swap-removal."""
    kind = action.kind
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
        return kind, state.eventId, action.index, action.price
    return kind, action.price


@cache
def _note_outcomes(option_id):
    """Project the live event rule onto the Actor's numeric branch fields."""
    empty = dict(note_payment=0, specified_note=None, specified_count=0, random_note_count=0)
    effect = note_descriptor(option_id)
    if effect is None:
        return ((1, empty),)
    applied = empty.copy()
    count = effect["count"]
    if effect["operation"] == "spend":
        applied["note_payment"] = count
    elif effect["selection"] == "specified":
        applied.update(specified_note=note_ids()[effect["melody"]], specified_count=count)
    else:
        applied["random_note_count"] = count
    chance = Fraction(*effect["probability"])
    return tuple((p, fields) for p, fields in ((1 - chance, empty), (chance, applied)) if p)


def event_branches(event_id: int, option_id: int):
    """Use the live R4 event marginal and the shared note effects."""
    outcomes = sim.EVENT_DATA[event_id][2][option_id][1]
    note_outcomes = _note_outcomes(option_id)
    return tuple(
        {"p": Fraction(n, d) * p, "coin_delta": delta, "rarity": rarity, **note_fields}
        for n, d, delta, rarity, _scope in outcomes if n
        for p, note_fields in note_outcomes
    )


def _event_numbers(branches):
    """Exact deterministic component plus explicitly random public effects."""
    transfers = {(row["specified_note"], row["specified_count"]) for row in branches}
    note, count = next(iter(transfers)) if len(transfers) == 1 else (None, 0)
    random_gain = sum(float(row["p"]) * row["random_note_count"] for row in branches)
    spend = max(row["note_payment"] for row in branches)
    coin = sum(float(row["p"]) * row["coin_delta"] for row in branches)
    random = bool(random_gain or spend or len(transfers) != 1)
    return note, count, spend, (random_gain, coin, float(random))


def _control(root):
    core, source = root.core, root.core.source
    completed = {floor for kind, floor, _ in sim.ROUTE[:core.node - 1] if kind == "BATTLE"}
    return [*(float(core.phase == phase) for phase in features.PHASES),
            *(float(core.shopReturnPhase == phase) for phase in features.RETURNS),
            core.node / 46, core.floor / 20, core.shopOrdinal / 4,
            core.coins / WALLET_CONTROL_SCALE, np.sign(core.coins) * np.log1p(abs(core.coins)) / 10,
            float(core.freeEnhance), core.paidIndex / 6, core.restocks / 2,
            float(core.firstInitial), float(core.P), float(core.Q), core.h / 10,
            core.k / 4, core.eventId != 0,
            float(source is not None and source.returnPhase == "SHOP"),
            float(source is not None and source.returnPhase == "END"),
            float(source is not None and source.rerollAllowed),
            float(root.shelf_cause == "RESTOCK"), root.shelf_generation / 6,
            1.,       # All modeled events have a complete menu.
            0., 0.,   # Keep the missing counter and presence channels for 10502.
            *(float(floor in completed) for floor in BATTLE_ROUTE)]


def _encode_state(root: JointRoot, belief: PublicNoteBelief | None, actions):
    """Encode one root's public state and its available note evidence."""
    ids = canonical_note_ids(root.setup.tower)
    order = [NOTE_INDEX[note] for note in ids]
    drop = pools_for(root.setup).D
    concertos, levels, present = load_rules().concerto_requirements(root.setup, ids)
    goods = [[0, -1, 0, 0, 0] for _ in range(8)]
    good_mask = [False] * 8
    for index, good in enumerate(root.full_stock):
        note = good.type == "note"
        goods[index] = [3 if note else good.role, ids.index(good.note_id) if note else -1,
                        good.quantity, good.base_price, good.price]
        good_mask[index] = not good.purchased
    menu = [[0, 0, 0] for _ in range(5)]
    enabled = {action.index for action in actions if action.kind in ("EVENT_OPTION", "SKIP_EVENT")}
    for index, option in enumerate(root.core.eventOptions):
        menu[index] = [1, option, option in enabled]
    table = belief.candidate_table() if belief is not None else {"values": (), "weights": ()}
    candidates = np.asarray(table["values"], dtype=np.int64).reshape(-1, 36)
    return dict(
        notes=np.asarray([root.notes[index] or 0 for index in order], dtype=np.int64),
        note_known=np.asarray([root.notes[index] is not None for index in order]),
        drop_mask=np.asarray([index in drop for index in order]),
        concertos=concertos, concerto_levels=levels, concerto_present=present,
        goods=np.asarray(goods, dtype=np.int64), good_mask=np.asarray(good_mask),
        menu=np.asarray(menu, dtype=np.int64), control=np.asarray(_control(root), dtype=np.float32),
        posterior_candidates=np.concatenate((candidates[:, :10], candidates[:, 10:23][:, order],
                                             candidates[:, 23:36][:, order]), -1),
        posterior_weights=np.asarray(table["weights"], dtype=np.float64),
        posterior_candidate_mask=np.ones(len(candidates), dtype=bool))


def _batch_states(rows):
    """Stack the roots; only their posteriors can differ in length."""
    width = max(len(row["posterior_weights"]) for row in rows)

    def stack(name):
        values = [row[name] for row in rows]
        if name.startswith("posterior_"):
            values = [np.pad(value, [(0, width - len(value)), (0, 0)][:value.ndim]) for value in values]
        return np.stack(values)

    return StateBatch(**{field.name: stack(field.name) for field in fields(StateBatch)})


def _encode_actions(root, actions):
    coordinates = {note: index for index, note in enumerate(canonical_note_ids(root.setup.tower))}
    slots = {good.sid: index for index, good in enumerate(root.full_stock)}
    rows, auxiliaries = [], []
    for action in actions:
        card = good = option = -1
        note, gain, spend, aux = None, 0, 0, (0., 0., 0.)
        if action.kind == "SELECT":
            card = action.index - 1
        elif action.kind in ("BUY", "BUY_NOTE"):
            good = slots[purchase_slot(action)]
            if action.kind == "BUY_NOTE":
                note, gain = root.full_stock[good].note_id, root.full_stock[good].quantity
        elif action.kind in ("EVENT_OPTION", "SKIP_EVENT"):
            option = action.index
            note, gain, spend, aux = _event_numbers(event_branches(root.core.eventId, option))
        rows.append((ACTION_KINDS.index(action.kind), card, good, option, action.price,
                     coordinates[note] if note else -1, gain, spend))
        auxiliaries.append(aux)
    return np.asarray(rows, dtype=np.int64), np.asarray(auxiliaries, dtype=np.float32)


def _advance_can_drop_notes(state):
    for kind, _floor, _value in sim.ROUTE[state.node - 1:]:
        if kind == "BATTLE":
            return True
        if kind in ("DRAW", "EVENT", "SHOP"):
            return False
    return False


def _concerto_change(state, raw):
    """Concerto levels each action adds to every root's stock at once."""
    notes, gains = raw[:, 5], raw[:, 6]
    stock = np.repeat(state.notes[:, None], len(raw), 1)
    stock[:, np.arange(len(raw)), np.maximum(notes, 0)] += gains
    after = highest_concerto_levels(stock, state.concertos[:, None], state.concerto_levels[:, None]).sum(-1)
    return after - highest_concerto_levels(state.notes, state.concertos, state.concerto_levels).sum(-1)[:, None]


def _immediate(roots, state, actions, raw, aux):
    """Each action's own potential and concerto change; NaN while its notes are random."""
    core = roots[0].core
    potential = np.zeros(len(actions), dtype=np.float32)
    advances, ends = np.zeros((2, len(actions)), dtype=bool)
    for column, action in enumerate(actions):
        returns = None
        if action.kind == "SELECT":
            offer = core.offer[action.index - 1]
            potential[column] = min(offer[3], offer[5]) - min(offer[3], offer[4])
            returns = core.source.returnPhase
        elif action.kind == "LEAVE":
            returns = core.shopReturnPhase
        elif action.kind in ("EVENT_OPTION", "SKIP_EVENT") and any(
                branch["rarity"] == "none" for branch in event_branches(core.eventId, action.index)):
            returns = "ADVANCE"
        advances[column], ends[column] = returns == "ADVANCE", returns == "END"
    drops = np.asarray([[_advance_can_drop_notes(root.core)] for root in roots])
    finished = np.asarray([[root.core.node > len(sim.ROUTE)] for root in roots])
    unknown = advances & drops | aux[:, 2].astype(bool) | ~state.note_known.all(-1, keepdims=True)
    concerto = np.where(unknown, np.float32(np.nan), _concerto_change(state, raw).astype(np.float32))
    return np.stack((np.broadcast_to(potential, concerto.shape), concerto), -1), ends | advances & finished


def prepare_inputs(roots, actions, preset, weight):
    """Encode the menu once, with each root's conditional posterior and pure-potential rows."""
    publics = tuple(root for root, _belief, _mass in roots)
    state = _batch_states([_encode_state(root, belief, actions) for root, belief, _mass in roots])
    raw, aux = _encode_actions(publics[0], actions)
    immediate, terminal = _immediate(publics, state, actions, raw, aux)
    # Identical effects share one pure prior; note purchases have none.
    core = publics[0].core
    pure_menu = sim.legal_actions(core)
    lookup = {potential_action_key(core, action): index for index, action in enumerate(pure_menu)}
    prior = np.asarray([lookup.get(potential_action_key(core, action), -1) for action in actions])

    def every_root(value):
        return np.broadcast_to(value, (len(publics), *value.shape))

    return {"pure_rows": np.stack([features.encode_actions(root.core, pure_menu, preset) for root in publics]),
            "joint_state": state, "joint_actions": ActionBatch(every_root(raw), every_root(aux)),
            "joint_to_pure": every_root(prior), "joint_immediate": immediate, "joint_terminal": terminal,
            "concerto_weight": np.float32(weight)}
