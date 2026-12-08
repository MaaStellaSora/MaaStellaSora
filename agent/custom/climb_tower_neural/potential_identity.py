@dataclass(frozen=True, slots=True)
class OfferBindings:
    cards: tuple[CardBinding, ...] = ()
    trekkers: tuple[tuple[int, Trekker], ...] = ()
    local_names: tuple[tuple[str, CardBinding], ...] = ()

    def commit(self, trekkers, provisional_matcher):
        trekkers.update(self.trekkers)
        for name, binding in self.local_names:
            provisional_matcher.remember(name, binding.item, estimated=binding.estimated)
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
    elif not all(candidates) or (single_role and not _common_roles(candidates)):
        _recover_catalogue_cards(screen, tracker, potentials, candidates, selected_offset,
                                 single_role, pending_level, levels)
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
