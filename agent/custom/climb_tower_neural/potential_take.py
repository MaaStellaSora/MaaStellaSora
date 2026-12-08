def commit_potential_take(runtime, pending: PendingPotentialTake):
    """Publish this Take's confirmed transition to its model and evidence consumers."""
    confirmation = pending.evidence.get("take_confirmation")
    if confirmation is None or runtime.pending_take is not pending:
        return False
    pending.tracker.selected(pending.potential)
    pending.tracker.close_potential_page()
    runtime.pending_take = None
    purchase = runtime.session.pending_drink_purchase
    if purchase is not None:
        purchase.observe_return(confirmation)
    enhancement = runtime.session.pending_enhancement
    if enhancement is not None and pending.data.params.potential_source == "enhance":
        enhancement.reward_taken = True
    core = screen.check_core_potential()
    anchors = [] if core else screen.get_rarity_anchors()
    page = PotentialTakePage(visible=bool(buttons or anchors or core))
    if not page.visible:
        return page
    # Selection and retry use the accepted offer's slots. A fresh layout must
    # account for the positions of all hits, so a missing hit cannot shrink it.
    rarities = tuple(card[2] for card in pending.page_signature) if before_take or check_offer else (
        ("core",) * 3 if core else tuple(rarity for rarity, _ in anchors))
    layouts = pending.layouts.get(len(rarities))
    if layouts is None or core != (rarities[0] == "core"):
        return page
    slots = rarity_anchors_by_slot(layouts, anchors)
    if slots is None or any(rarities[i] != rarity for i, (rarity, _) in slots.items()):
        return page
    if len(slots) > 1:
        # Take can appear before the selected card has finished rising. Align
        # the existing rarity anchors by the same offset used for text ROIs.
        tops = [box[1] + (pending.selected_offset if i == page.selected_index else 0)
                for i, (_, box) in slots.items()]
        if max(tops) - min(tops) > 3:
            return page
    page.titles = tuple(clean_name(p.name) for p in potentials)
    original_bindings = getattr(pending.data, "bindings", ())
    has_estimates = any(binding.estimated for binding in original_bindings)
    bindings = None
    badges_read = True
    if pending.tracker.provisional_items or has_estimates:
        try:
            read_recommendations(screen, potentials)
        except PotentialObservationIncomplete:
            badges_read = False
    if (badges_read and before_take and not has_estimates
            and not any(binding.item.get("provisional") for binding in original_bindings)):
        try:
            bindings = resolve_card_bindings(screen, pending.tracker, potentials,
                pending.selected_offset, single_role=single_role, pending_level=pending.selected_level)
            if any(binding.estimated for binding in bindings):
                bindings = None  # Check an estimated name against the visible levels.
        except PotentialObservationIncomplete:
            pass
    page.levels = tuple((p.index, p.old_level, p.new_level) for p in potentials
                        if 0 <= p.old_level < p.new_level <= MAX_POTENTIAL_LEVEL)
    if not badges_read or len(page.levels) != len(potentials):
        return page
    if has_estimates:
        page.same_inferred_offer = all(
            clean_name(p.name) == clean_name(original.name) and _same_badge(p, original)
            for p, original in zip(potentials, pending.data.potentials))
    # A complete title can confirm the same official ID after OCR missed a glyph.
    if has_estimates and not (page.signature == pending.page_signature
                              and all(b.item.get("potential_id") is not None for b in original_bindings)):
        page.identity_observed = page.identity_observed and any(
            current != original and (
                not binding.estimated
                or (isinstance(current[0], int) and current[1] != original[1]))
            for current, original, binding in zip(page.signature, pending.page_signature, original_bindings))
        page = read_potential_take_page(screen, pending, buttons=buttons, allow_unselected=True)
        absent_frames = 0 if page.visible else absent_frames + 1
        page_left = page_left or absent_frames >= 2
        # Compare what was on screen at Take. The next menu can be readable
        # before its cards have catalogue identities or even a Take button.
        if page.titles and not (page.identity_observed and page.signature == original.signature):
            if page.titles != original.titles:
                return "potential_cards_changed", page.titles
            changed_levels = tuple(level for level in page.levels if level not in original.levels)
            if changed_levels:
                return "potential_cards_changed", (page.titles, changed_levels)
            if page.identity_observed and page.signature is not None:
                return "potential_cards_changed", page.signature
        if page_left and page.selected_index >= 0:
            if page.titles:
                return "potential_page_reappeared", page.titles
            incomplete_frames += 1
            if incomplete_frames >= 3:
                return "potential_page_reappeared", page.selected_index
        else:
            incomplete_frames = 0
        page = read_potential_take_page(screen, pending, buttons=buttons, check_offer=True)
        same = ((page.identity_observed or (page.same_inferred_offer and page.titles == original.titles))
                and page.signature == pending.page_signature and page.selected_index == pending.potential.index)
