"""Translate a visible menu and each possible route to the one-network layout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..critic.vendor import stella_sim as sim
from ._features import EVENT_IDS, FACTS, KINDS, OPTION, owned, pooled
from .note_belief import PublicNoteBelief
from .note_kernel import pools_for
from .note_rules import COMMON_NOTE_IDS, NOTE_INDEX, TOWER_NOTE_IDS, NoteSetup, load_rules
from .shelf import ShopGood, purchase_slot


PHASES = ("PAGE", "ENHANCE_PAGE", "EVENT", "SHOP")
RARITIES = ("regular", "rare", "common")
TOWER_ORDER = ("光土", "水风", "火暗")


@dataclass(frozen=True, slots=True)
class JointRoot:
    core: sim.PublicState
    notes: tuple[int | None, ...]
    setup: NoteSetup
    full_stock: tuple[ShopGood, ...] = ()
    surprise_exhausted: bool = False


def canonical_note_ids(tower):
    """The active tower's elements follow the seven general notes."""
    offset = TOWER_ORDER.index(tower)
    towers = TOWER_ORDER[offset:] + TOWER_ORDER[:offset]
    return COMMON_NOTE_IDS + tuple(note for name in towers for note in TOWER_NOTE_IDS[name])


def _model_roles(core):
    """The model learned every party with the higher-target support first. The rules treat both supports alike."""
    def targets(role):
        rows = [[target for r, q, target, _, count in core.H if (r, q) == (role, quality) for _ in range(count)]
                + list(core.pools[2 * role + quality - 3]) for quality in (1, 2)]
        return sum(map(sum, rows)), *(row.count(target) for row in rows for target in (1, 3, 6))

    return (1, 2, 3) if targets(2) >= targets(3) else (1, 3, 2)


def _potentials(core, out, roles):
    # An unclaimed new card is still in the pool. The network sums each
    # role's twelve embeddings, so identity and pool order stay with Maa.
    for role, slots in zip(roles, out.reshape(3, 12)):
        codes = [owned(q - 1, target, level) for r, q, target, level, count in core.H
                 if r == role for _ in range(count)]
        for quality in range(2):
            codes.extend(pooled(quality, target) for target in core.pools[2 * (role - 1) + quality])
        slots[:len(codes)] = sorted(codes)


def encode_facts(root: JointRoot, belief: PublicNoteBelief | None, count, weight):
    core, source = root.core, root.core.source
    facts = np.zeros((), FACTS)
    shelf = core.phase == "SHOP" or source is not None and source.returnPhase == "SHOP"
    drops = (0, 0, 0, 0, 0)
    if belief is not None:
        # Only past packages are public. Future allocations differ across branches.
        first = belief.branches[0].latent
        fought = belief.completed_battles
        drops = (first.surprise_used, first.boss_need_recovery,
                 first.early_extra_floor in fought, first.middle_extra_floor in fought,
                 sum(floor in fought for floor in first.late_extra_floors))
        # Sum before packing to avoid rounding each branch to the transport dtype.
        missed = [0.] * 5
        for branch in belief.branches:
            missed[min(branch.latent.surprise_failures, 4)] += branch.weight
        facts["failures"] = missed
    elif root.surprise_exhausted:
        # The closed route proves these two counts even with missing inventory.
        drops = (4, 0, 0, 0, 2)
        facts["failures"][0] = 1
    facts["run"] = (
        PHASES.index(core.phase), core.node, core.coins, 0 if core.freeEnhance else 1 + core.paidIndex,
        core.restocks, core.P, core.Q, min(core.h, 10), core.k, 1 + RARITIES.index(source.rarity) if source else 0,
        source is not None and source.roleMode == "any", core.eventId - 100 if core.eventId else 0,
        shelf, *drops, count)
    facts["seen"][[event - 101 for event in core.seen]] = 1
    for field, rows in (("enhance", core.eBel), ("fight", core.cBel)):
        for successes, failures, probability in rows:
            facts[field][4 * successes + failures] = float(probability)

    roles = _model_roles(core)
    _potentials(core, facts["potential"], roles)
    for row, (new, role, quality, target, old, shown, _) in zip(facts["cards"], core.offer):
        row[:] = new, roles.index(role) + 1, quality - 1, target, old, shown

    ids = canonical_note_ids(root.setup.tower)
    order = [NOTE_INDEX[note] for note in ids]
    facts["notes"] = [root.notes[index] or 0 for index in order]
    drop = pools_for(root.setup).D
    facts["drop"] = [index in drop for index in order]
    facts["concerto"] = load_rules().concerto_layout(root.setup, ids)
    if shelf:
        for row, good in zip(facts["goods"], root.full_stock):
            if not good.purchased:
                note = good.type == "note"
                row[:] = 3 if note else good.role, ids.index(good.note_id) + 1 if note else 0, good.quantity, good.price
    facts["weight"] = weight
    return facts


def encode_options(root: JointRoot, plans):
    """Encode physical clicks against the same shelf rows as encode_facts."""
    slots = {good.sid: i for i, good in enumerate(root.full_stock)}
    options = np.zeros(len(plans), OPTION)
    for row, (action, basket) in zip(options, plans):
        row["kind"] = KINDS.index(action.kind)
        row["price"] = action.price
        if action.kind == "SELECT":
            row["card"] = action.index
        elif action.kind == "BUY":
            row["good"] = slots[purchase_slot(action)] + 1
        elif action.kind == "EVENT_OPTION":
            row["event"] = EVENT_IDS.index(action.index)
        row["basket"] = sum(1 << slots[purchase_slot(item)] for item in basket)
    return options
