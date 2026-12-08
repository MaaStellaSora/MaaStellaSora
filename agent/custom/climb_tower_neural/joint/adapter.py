"""Translate Maa's public observations without losing physical shop slots."""
from dataclasses import dataclass, replace

import numpy as np

from ..critic import features
from ..critic.vendor import stella_sim as sim
from ..note_catalog import has_purchase_capacity, melodies_by_id
from ..session import ShelfView
from .shelf import ShelfProjection, project_shelf
from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.world_aux import purchase_action, purchase_slot


@dataclass(frozen=True)
class PreparedShop:
    state: sim.PublicState
    actions: tuple[sim.Action, ...]
    shelf: ShelfView
    projection: ShelfProjection
    note_observation_reason: str | None


    def purchase_item(self, action: sim.Action):
        return self.shelf.item(purchase_slot(action) + 1)


def prepare_shop(state, candidates, shelf: ShelfView, purchase_inventory, *, enhancement_cost,
                 note_observation_reason=None) -> PreparedShop:
    projection = project_shelf(shelf.items)
    items = {good.sid + 1: good for good in projection.goods}
    stock = [list(row) for row in sim.EMPTY_STOCK]
    for good in items.values():
        if good.type == "drink" and not good.purchased:
            stock[good.role - 1][sim.DRINK_PRICES.index(good.price)] += 1
    melodies = melodies_by_id()
    actions = []
    for candidate in candidates:
        if candidate.kind != "BUY":
            actions.append(candidate)
            continue
        good = items.get(candidate.index)
        if good is None or good.purchased:
            continue
        if good.type == "drink":
            action = purchase_action(good.sid, good.price, role=good.role)
        else:
            count = purchase_inventory.get(melodies[good.note_id])
            if count is None or not has_purchase_capacity(count):
                continue
            action = purchase_action(good.sid, good.price, note_id=good.note_id)
        actions.append(action)
    core = replace(state, phase="SHOP", stock=tuple(map(tuple, stock)), firstInitial=False,
        freeEnhance=enhancement_cost == 0, paidIndex=sim.PRICES.index(enhancement_cost) if enhancement_cost else 0)
    return PreparedShop(core, tuple(actions), shelf, projection, note_observation_reason)


def deployment_pure_rows(roots, preset, menus):
    """Use Maa's explicit 36-slot DeploymentPreset path, not training ranges."""
    states = tuple(root.public_state.core for root in roots)
    width = max(1, max(map(len, menus), default=0))
    raw = np.zeros((len(roots), width, features.FEATURE_DIM), dtype=np.float32)
    valid = np.zeros((len(roots), width), dtype=bool)
    for row, (state, actions) in enumerate(zip(states, menus)):
        if actions:
            raw[row, :len(actions)] = features.encode_actions(state, actions, preset)
            valid[row, :len(actions)] = True
        else:
            raw[row, 0, :features.STATE_DIM] = features.encode_state(state, preset)
    return raw, valid


def prepare_inputs(public_roots, actions, preset, *, weight):
    """Encode explicit complete menus with each route's conditional posterior."""
    from .vendor.actor.NeuralNetwork.trainer.stella.joint_current.inputs import (
        collate_joint_roots, encode_root,
    )

    menu = tuple(actions)
    encoded = []
    for public, belief, _mass in public_roots:
        public = replace(public, concerto_weight=weight)
        encoded.append(encode_root(public, belief=belief, actions=menu))
    pure_actions = tuple(tuple(sim.legal_actions(root.public_state.core)) for root in encoded)
    return collate_joint_roots(tuple(encoded),
        pure_rows=deployment_pure_rows(encoded, preset, pure_actions), pure_actions=pure_actions)
