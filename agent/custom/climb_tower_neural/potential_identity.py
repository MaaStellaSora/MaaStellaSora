"""Resolve OCR card titles to the team's catalogue or provisional bag slots.

Page probes return bindings with their supporting evidence. Only accepting an
offer may remember a portrait or name for later pages.
"""
from dataclasses import dataclass, replace

import numpy as np

from custom.climb_tower.climb_tower_potential.context import Trekker

from .name_matching import catalogue_title_matches, clean_name
from .potential_holdings import PotentialObservationIncomplete
from .provisional_cards import CardBinding, CardReading, matches_held_level, matches_target


@dataclass(frozen=True, slots=True)
class OfferBindings:
    cards: tuple[CardBinding, ...] = ()
    trekkers: tuple[tuple[int, Trekker], ...] = ()
    local_names: tuple[tuple[str, CardBinding], ...] = ()

    def commit(self, trekkers, provisional_matcher):
        trekkers.update(self.trekkers)
        for name, binding in self.local_names:
            provisional_matcher.remember(name, binding.item, estimated=binding.estimated)


def _trekker_roi(potential, selected_offset):
    roi = list(potential.layout.trekker_roi)
    if potential.selected:
        roi[1] -= selected_offset
    return roi


def _common_roles(candidates):
    return set.intersection(*({item["role"] for item in items} for items in candidates))


def _matching_portraits(screen, card, offset, portraits, roles=None):
    x, y, width, height = _trekker_roi(card, offset)
    roi = [x - 15, y - 15, width + 30, height + 30]
    return {role for role, image in portraits.items()
            if (roles is None or role in roles) and screen.match_trekker(image, roi)}


def _filter_portrait_roles(screen, tracker, potentials, candidates, selected_offset, *, portraits=None):
    if portraits is None:
        portraits = {role: trekker.image for role, trekker in tracker.trekkers.items() if trekker.image.size}
    for potential, items in zip(potentials, candidates):
        roles = {item["role"] for item in items}
        if len(roles) < 2 or not roles.intersection(portraits):
            continue
        matched = _matching_portraits(screen, potential, selected_offset, portraits, roles)
        if len(matched) == 1:
            items[:] = [item for item in items if item["role"] in matched]


def _recover_catalogue_cards(screen, tracker, potentials, candidates, offset, single_role, pending_level, levels):
    local_role = tracker.provisional_items[0]["role"] if tracker.provisional_items else None
    page_roles = set()
    if single_role and local_role is None:
        peers = [items for card, items in zip(potentials, candidates)
                 if items and tracker.name_index.local_exact(card.name)]
        if peers:
            page_roles = _common_roles(peers)
            if len(page_roles) == 1:
                for items in candidates:
                    items[:] = [item for item in items if item["role"] in page_roles]
    if all(candidates):
        return False
    portraits = {role: trekker.image for role, trekker in tracker.trekkers.items() if trekker.image.size}
    taken = {items[0]["identity"] for items in candidates if len(items) == 1}
    recovered = False
    for card, items in zip(potentials, candidates):
        if items or not clean_name(card.name):
            continue
        roles = page_roles
        if len(roles) != 1 and portraits:
            roles = _matching_portraits(screen, card, offset, portraits)
        owner = next(iter(roles)) if len(roles) == 1 else None
        if local_role is not None and owner in (None, local_role):
            continue
        exact = [item for item in tracker.name_index.local_exact(card.name)
                 if item["rarity_class"] == card.rarity and (owner is None or item["role"] == owner)]
        eligible = []
        for item in exact or tracker.catalogue.values():
            if (item.get("potential_id") is not None and item["identity"] not in taken
                    and item["rarity_class"] == card.rarity and (owner is None or item["role"] == owner)
                    and (card.core or card.old_level < 0
                         or matches_held_level(item, card.old_level, levels, pending_level))):
                eligible.append(item)
        best = catalogue_title_matches(card.name, eligible, tracker.name_index.name_field)
        if owner is not None and len(best) != 1:
            pool = best or eligible
            if card.recommended or card.recommended_level >= 0:
                pool = [item for item in pool if matches_target(card.recommended_level, item["target_level"])] or pool
            best = catalogue_title_matches(card.name, pool, tracker.name_index.name_field, closest_within_role=True)
        if len(best) == 1:
            items.append(dict(best[0], identity_runtime_status="inferred",
                              identity_runtime_basis="known_role_closest_title" if owner is not None
                              else "party_title_missing_one_glyph"))
            recovered = True
        elif local_role is not None:
            # A known portrait cannot be assigned to the uncatalogued teammate.
            raise PotentialObservationIncomplete("潜能名称尚未对应已识别角色头像，等待下一帧识别")
    return recovered


def _bind_local_slots(screen, tracker, potentials, candidates, selected_offset, levels, *, single_role, pending_level,
                      ignore_recommendations=False):
    observed = [CardReading(p.name, p.rarity, p.recommended_level, None if p.core else p.old_level)
                for p in potentials]
    readings = ([CardReading(r.name, r.rarity_class, None, r.old_level) for r in observed]
                if ignore_recommendations else observed)
    # Catalogue uniqueness is only partial when a teammate uses bag slots.
    # Keep exact local names in the same candidate set until role, held level
    # and portraits have disambiguated them, including mixed enhancements.
    for items, reading in zip(candidates, readings):
        if not items:
            continue
        shared = tracker.provisional_matcher.name_candidates(
            tracker.provisional_items, reading.name, reading.rarity_class)
        if not shared:
            continue
        binding = tracker.provisional_matcher.resolve_page([reading], [[]], tracker.provisional_items,
            levels, pending_level=pending_level, inferred_groups=tracker.holdings.inferred_groups)[0]
        for item in shared:
            confirmed = not ignore_recommendations and binding.item is item and not binding.estimated
            items.append(dict(item, identity_runtime_status="confirmed" if confirmed else "inferred",
                              identity_runtime_basis="provisional_name"))
    for i, (items, reading) in enumerate(zip(candidates, readings)):
        candidates[i] = [item for item in items
                         if (matches_target(reading.target_level, item["target_level"])
                             or item in tracker.name_index.local_exact(reading.name)
                             and len(items) == 1)
                         and (reading.old_level is None or reading.old_level < 0
                              or matches_held_level(item, reading.old_level, levels, pending_level))]
    known_portrait = _recover_catalogue_cards(screen, tracker, potentials, candidates, selected_offset,
                                              single_role, pending_level, levels)
    if (single_role and known_portrait) or (all(candidates) and (not single_role or _common_roles(candidates))):
        return
    if single_role:
        local_page_supported = all(
            not any(item in tracker.name_index.local_exact(p.name) for item in items)
            or tracker.provisional_matcher.name_candidates(tracker.provisional_items, p.name, p.rarity)
            for p, items in zip(potentials, candidates))
        if not local_page_supported:
            local_role = tracker.provisional_items[0]["role"]
            known_roles = {item["role"] for items in candidates for item in items
                           if item["role"] != local_role}
            if known_roles:
                known_support = max(sum(any(item["role"] == role for item in items)
                                        for items in candidates) for role in known_roles)
                local_support = sum(any(
                    matches_target(reading.target_level, item["target_level"])
                    and (reading.old_level is None or reading.old_level < 0
                         or matches_held_level(item, reading.old_level, levels, pending_level))
                    for item in tracker.provisional_matcher.name_candidates(
                        tracker.provisional_items, reading.name, reading.rarity_class))
                    for reading in readings)
                local_page_supported = local_support > known_support
        if local_page_supported:
            # A catalogue hit with no known local alias can still be a shared
            # title. Require stronger positive local-name evidence; one unreadable
            # known-page title supplies none. The solver below checks feasibility.
            candidates[:] = [[] for _ in potentials]
    # Resolve shared roles before assigning unnamed local cards: if the
    # shared card is local, its slot must already be occupied in that assignment.
    _filter_portrait_roles(screen, tracker, potentials, candidates, selected_offset)
    matcher = tracker.provisional_matcher
    transfers = matcher.correct_held_slots(observed, candidates, tracker.provisional_items, levels, tracker.holdings)
    if transfers:
        levels = levels.copy()
        for index, (previous, correct) in transfers.items():
            levels[correct] = levels.pop(previous)
            item = next(item for item in tracker.provisional_items if item["identity"] == correct[1])
            candidates[index] = [dict(item, identity_runtime_status="confirmed",
                identity_runtime_basis="provisional_holding_corrected", identity_reassigned_from=previous[1])]
    fixed = {}
    preferred = {}
    returned_to_pool = {correct[1]: previous[1] for previous, correct in transfers.values()}
    if pending_level is None:
        role = tracker.provisional_items[0]["role"]
        for quality, offset in (("rare", 0), ("common", 1)):
            indices = [i for i, row in enumerate(readings)
                       if not candidates[i] and row.rarity_class == quality and row.old_level == 0]
            pool_index = 2 * (role - 1) + offset
            slots = tracker.identity_pools.slots[pool_index]
            if indices and len(indices) == len(slots):
                # Guessed positions remain useful model state, but a clear
                # later page must be able to correct their identities.
                for i, key, inferred in zip(indices, slots, tracker.identity_pools.inferred[pool_index]):
                    if key in returned_to_pool:
                        preferred[i] = returned_to_pool[key]
                    elif key is not None:
                        (preferred if inferred else fixed)[i] = key
    bindings = matcher.resolve_page(readings, candidates, tracker.provisional_items,
        levels, pending_level=pending_level, inferred_groups=tracker.holdings.inferred_groups, full_pool_slots=fixed or None,
        preferred_pool_slots=preferred or None,
        ribbon_hints=[r.target_level for r in observed] if ignore_recommendations else None)
    for i, binding in enumerate(bindings):
        if not candidates[i] and binding.item and binding.item.get("provisional"):
            candidates[i] = [dict(binding.item,
                identity_runtime_status="inferred" if binding.estimated or ignore_recommendations else "confirmed",
                identity_runtime_basis="provisional_recommendation_fallback" if ignore_recommendations else binding.method)]


def resolve_card_bindings(screen, tracker, potentials, selected_offset, *, single_role=False,
                          pending_level=None) -> tuple[CardBinding, ...]:
    """Resolve shared names from this page, held levels and this run's portraits."""
    candidates = [tracker.name_index.known_candidates(p.name, rarity=p.rarity) for p in potentials]
    levels = tracker.holdings.levels()
    if tracker.provisional_items:
        named = candidates
        for ignore_recommendations in (False, True):
            candidates = [items.copy() for items in named]
            _bind_local_slots(screen, tracker, potentials, candidates, selected_offset, levels, single_role=single_role,
                              pending_level=pending_level, ignore_recommendations=ignore_recommendations)
            if all(candidates) and (not single_role or _common_roles(candidates)):
                break
    elif not all(candidates) or (single_role and not _common_roles(candidates)):
        _recover_catalogue_cards(screen, tracker, potentials, candidates, selected_offset,
                                 single_role, pending_level, levels)
    if any(len(items) != 1 for items in candidates) or (single_role and not _common_roles(candidates)):
        _disambiguate_roles(screen, tracker, potentials, candidates, selected_offset, single_role, pending_level, levels)
    return tuple(CardBinding((item,), estimated=item.get("identity_runtime_status") == "inferred",
                             method=item.get("identity_runtime_basis", "known_catalogue"),
                             runtime_status=item.get("identity_runtime_status"))
                 for (item,) in candidates)


def _disambiguate_roles(screen, tracker, potentials, candidates, selected_offset, single_role, pending_level, levels):
    def same_role():
        if single_role:
            roles = _common_roles(candidates)
            for items in candidates:
                items[:] = [item for item in items if item["role"] in roles]
        if any(not items for items in candidates):
            raise PotentialObservationIncomplete("本帧潜能名称、角色或持有等级尚未对应")

    same_role()
    for potential, items in zip(potentials, candidates):
        if len(items) > 1 and not potential.core and potential.old_level >= 0:
            items[:] = [item for item in items
                        if matches_held_level(item, potential.old_level, levels, pending_level)]
    same_role()
    if any(len(items) > 1 for items in candidates):
        portraits = {role: trekker.image for role, trekker in tracker.trekkers.items() if trekker.image.size}
        # A distinct card on a mixed enhancement page can also bind its
        # portrait for another card in the same frame, without changing state.
        for potential, items in zip(potentials, candidates):
            if len(items) == 1 and (potential.core or matches_held_level(
                    items[0], potential.old_level, levels, pending_level)):
                role = items[0]["role"]
                if role not in portraits:
                    portraits[role] = screen.crop_screenshot(_trekker_roi(potential, selected_offset)).copy()
        _filter_portrait_roles(screen, tracker, potentials, candidates, selected_offset, portraits=portraits)
        same_role()
    if any(len(items) != 1 for items in candidates):
        raise PotentialObservationIncomplete("本帧同名潜能的角色尚未确认")


def bind_offer_cards(screen, tracker, potentials, selected_offset, *, single_role) -> OfferBindings:
    """Prepare page-local bindings and the evidence to remember on acceptance."""
    bindings = resolve_card_bindings(screen, tracker, potentials, selected_offset, single_role=single_role)
    keys = [(binding.item["role"], binding.item["identity"]) for binding in bindings]
    if len(set(keys)) != len(keys):
        raise PotentialObservationIncomplete("本帧候选包含重复潜能身份，等待下一帧识别")
    for card, binding in zip(potentials, bindings):
        item = binding.item
        previous = item.get("identity_reassigned_from", item["identity"])
        if not card.core and tracker.holdings.level((item["role"], previous)) != card.old_level:
            raise PotentialObservationIncomplete("本帧潜能等级与已确认持有尚未一致，等待下一帧识别")
    cards, local_names = [], []
    trekkers = dict(tracker.trekkers)
    for card, binding in zip(potentials, bindings):
        item = binding.item
        role = item["role"]
        if role not in trekkers:
            trekkers[role] = Trekker(index=role - 1, image=np.array([]), is_main=role == 1)
        trekker = trekkers[role]
        if not trekker.image.size and (item.get("provisional") or not binding.estimated):
            image = screen.crop_screenshot(_trekker_roi(card, selected_offset)).copy()
            trekkers[role] = replace(trekker, image=image)
        if item.get("provisional"):
            local_names.append((card.name, binding))
        elif binding.method == "known_catalogue":
            # A held level or portrait can settle the slot while the title remains ambiguous.
            title_match = tracker.name_index.match_known(card.name, role=role, rarity=card.rarity)
            binding = replace(binding, catalogue_match=title_match)
        cards.append(binding)
    for card, binding in zip(potentials, cards):
        card.trekker = trekkers[binding.item["role"]]
    changed = tuple((role, trekker) for role, trekker in trekkers.items()
                    if tracker.trekkers.get(role) is not trekker)
    return OfferBindings(tuple(cards), changed, tuple(local_names))
