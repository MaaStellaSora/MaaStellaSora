"""Presets, trackers and reward pages shared by the tower regression tests."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural.critic.environment import sim
from custom.climb_tower_neural.observation import ObservationTracker
from custom.climb_tower_neural.pool_identity import pool_contract
from custom.climb_tower_neural.potential_identity import OfferBindings
from custom.climb_tower_neural.route_research import RouteResearchEvidence
from custom.climb_tower_neural.route_state import RouteState, replace


def live_model():
    """Exercise the real actor with an empty note setup and no recorded drops."""
    from custom.climb_tower_neural.joint.inputs import JointRoot
    from custom.climb_tower_neural.joint.note_rules import NoteSetup
    from custom.climb_tower_neural.value_model import ValueModel

    def roots(state, routes, *, shop_menu):
        setup = NoteSetup(tower="水风", main_disc_ids=(None,) * 3)
        return ((JointRoot(state, (0,) * 13, setup, shop_menu.goods if shop_menu else ()), None, 1.),)

    return ValueModel(joint=SimpleNamespace(prepare_scoring=roots))


def initial_843():
    """The explicit ordered 8+4+3 preset given in potential state space section 1.3."""
    pools = ((6, 0, 6), (6, 6, 0, 0, 6, 6, 6, 0, 6),
             (6, 0, 6), (6, 6, 0, 0, 0, 0, 0, 0, 0),
             (6, 0, 0), (0, 6, 0, 0, 0, 6, 0, 0, 0))
    return sim.PublicState(pools=pools, cap=sum(map(sum, pools)))


def deployment_preset(**fields):
    """Build a synthetic preset with the same pool fields as the live bag compiler."""
    pools, identities, evidence = pool_contract(fields["party"], fields.get("language", "jp"))
    return dict(fields, pools=pools, pool_identity_order=identities, pool_order_evidence=evidence)


def tracker_from(state):
    tracker = ObservationTracker.__new__(ObservationTracker)
    tracker._route = RouteState(state, ((state.node, state.k, state.cBel, sim.ONE),))
    tracker.route_research, tracker.logger = RouteResearchEvidence(None), Mock()
    return tracker


def sample_party():
    party = []
    for role in range(1, 4):
        targets = [dict(potential_id=role * 100 + i, name_ja_jp=f"card_{role}_{i}",
                        rarity_class=quality, target_level=level)
                   for i, (quality, level) in enumerate(
                       [("rare", n) for n in (6, 6, 0)]
                       + [("common", n) for n in (6, 6, 6, 0, 0, 0, 0, 0, 0)])]
        party.append(dict(role=role, targets=targets))
    return party


def tracker_at_quiz(*, collector=None):
    """The real tracker and simulator after the core pick; no network inference or checkpoint load."""
    party = sample_party()
    tracker = ObservationTracker(deployment_preset(name="wallet-state", party=party), Mock(),
                                 SimpleNamespace(model_id="state-test"), collector)
    tracker.observe_route("CORE", 480)
    tracker._route = replace(tracker.route, state=replace(tracker.state, phase="ADVANCE"))
    return tracker


def page(tracker, coins, quality, source="default"):
    """One offer as the reader hands it over: cards bound, reward source classified."""
    identity = 100 if quality == "rare" else 103
    card = SimpleNamespace(index=0, name=tracker.catalogue[identity]["name_ja_jp"], rarity=quality,
                           old_level=0, new_level=1)
    offer = SimpleNamespace(params=SimpleNamespace(potential_source=source),
        current_coin=coins, potentials=[card], core_potential=False, level_upped=False, refresh_count=0,
        offer_bindings=OfferBindings(), resolved_items=(tracker.catalogue[identity],))
    offer.reward_source = tracker.route.reward_source(offer)
    return offer
