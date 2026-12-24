"""Confirm a single potential receipt through the native Pipeline."""
from dataclasses import dataclass, field

from custom.climb_tower.climb_tower_potential.context import Potential

from .critic.rules import MAX_POTENTIAL_LEVEL
from .interactor import Interactor, failed_pipeline_step
from .ui_flow import with_frame_context
from .name_matching import clean_name
from .observation import PotentialObservationIncomplete
from .pages import BAG_RETURN_PAGES, BY_NAME, classify
from .potential_identity import resolve_card_bindings
from .potential_reading import OBSERVED, POTENTIAL_NODE, card_signature, rarity_anchors_by_slot, read_recommendations
from .provisional_cards import matches_target


@dataclass
class PendingPotentialTake:
    potential: object
    selected_offset: int
    layouts: object
    tracker: object
    page_signature: tuple
    page_key: tuple | None = None
    data: object = None
    evidence: dict[str, str | dict] = field(default_factory=dict)
    offer_id: str | None = None

    @property
    def selected_level(self):
        identity, role, _, _, level = self.page_signature[self.potential.index]
        return (role, identity), level


@dataclass
class PotentialTakePage:
    signature: tuple | None = None
    selected_index: int = -1
    button: list | None = None
    visible: bool = False
    identity_observed: bool = True
    titles: tuple[str, ...] = ()
    levels: tuple[tuple[int, int, int], ...] = ()
    same_inferred_offer: bool = False


def _same_badge(first, second):
    return (first.recommended == second.recommended
            and (first.recommended_level == second.recommended_level
                 or min(first.recommended_level, second.recommended_level) < 0))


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
    runtime.collector.selection_confirmed("potential_page_transition")
    return True


def read_potential_take_page(screen, pending, *, buttons=None, allow_unselected=False,
                             check_offer=False, before_take=False):
    """Read actual selection and the complete card page, without changing state."""
    if buttons is None:
        buttons = screen.get_select_button()
    # A Take button locates the raised card. The selection and confirmation
    # loops can also observe an aligned layout before a button appears.
    if len(buttons) != 1 and not (allow_unselected and not buttons):
        return PotentialTakePage(visible=bool(buttons))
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
    if buttons:
        page.button = buttons[0]
        page.selected_index = next((i for i, layout in enumerate(layouts)
            if layout.x_bound[0] <= page.button[0] <= layout.x_bound[1]), -1)
        if page.selected_index < 0:
            return page
    if len(slots) > 1:
        # Take can appear before the selected card has finished rising. Align
        # the existing rarity anchors by the same offset used for text ROIs.
        tops = [box[1] + (pending.selected_offset if i == page.selected_index else 0)
                for i, (_, box) in slots.items()]
        if max(tops) - min(tops) > 3:
            return page
    potentials = []
    for i, (layout, rarity) in enumerate(zip(layouts, rarities)):
        if screen.context.tasker.stopping:
            return page
        offset = pending.selected_offset if i == page.selected_index else 0
        roi = list(layout.core_potential_roi if core else layout.general_potential_roi)
        roi[1] -= offset
        name = screen.get_potential_name(roi)
        if not clean_name(name):
            return page
        potentials.append(Potential(layout, index=i, name=name, rarity=rarity,
                                    selected=i == page.selected_index))
    page.titles = tuple(clean_name(p.name) for p in potentials)
    # Only the frame before our first Take is known to have the original
    # source. A following reward can instead be a mixed enhancement page.
    single_role = (before_take and not core and pending.data is not None
                   and pending.data.params.potential_source != "enhance")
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
    # Selecting a card changes its pose, not the already observed offer.
    # Before our first Take, verify every live identity/rarity and the target
    # Take slot, then reuse the complete offer levels instead of OCRing the
    # selected number's animation. Later pages always get fresh level reads.
    reuse_offer_levels = (before_take and page.selected_index == pending.potential.index
        and bindings is not None
        and tuple((b.item["identity"], b.item["role"], p.rarity) for p, b in zip(potentials, bindings))
            == tuple(card[:3] for card in pending.page_signature)
        and all(0 <= card[3] < card[4] <= MAX_POTENTIAL_LEVEL for card in pending.page_signature))
    for i, potential in enumerate(potentials):
        old, new = 0, 1
        if not core:
            if reuse_offer_levels:
                old, new = pending.page_signature[i][3:]
            else:
                roi = list(potential.layout.general_potential_level_roi)
                roi[1] -= pending.selected_offset if i == page.selected_index else 0
                old, new = screen.get_potential_level(roi)
        potential.old_level, potential.new_level = old, new
    page.levels = tuple((p.index, p.old_level, p.new_level) for p in potentials
                        if 0 <= p.old_level < p.new_level <= MAX_POTENTIAL_LEVEL)
    if not badges_read or len(page.levels) != len(potentials):
        return page
    if has_estimates:
        page.same_inferred_offer = all(
            clean_name(p.name) == clean_name(original.name) and _same_badge(p, original)
            for p, original in zip(potentials, pending.data.potentials))
    if before_take and has_estimates:
        # A guess belongs to the accepted offer. OCR changes while selecting
        # must not permute its slots or fabricate a different reward page.
        if len(original_bindings) != len(potentials) or any(
                (p.rarity, p.old_level, p.new_level) != card[2:]
                or (clean_name(p.name) != clean_name(original.name) and not _same_badge(p, original)
                    and not matches_target(p.recommended_level, binding.item["target_level"]))
                for p, card, binding, original in zip(potentials, pending.page_signature,
                                                     original_bindings, pending.data.potentials)):
            return page
        bindings = original_bindings
    if bindings is None:
        try:
            bindings = resolve_card_bindings(screen, pending.tracker, potentials,
                pending.selected_offset, single_role=single_role, pending_level=pending.selected_level)
        except PotentialObservationIncomplete:
            return page
    # A known following reward can prove a transition despite guesses on the
    # original offer. A clearer reading that merely rebinds its local slots
    # cannot: compare confirmed slots, or official identities of another role.
    page.identity_observed = not any(binding.estimated for binding in bindings)
    page.signature = tuple(card_signature(binding.item, p.rarity, p.old_level, p.new_level)
                           for p, binding in zip(potentials, bindings))
    # A complete title can confirm the same official ID after OCR missed a glyph.
    if has_estimates and not (page.signature == pending.page_signature
                              and all(b.item.get("potential_id") is not None for b in original_bindings)):
        page.identity_observed = page.identity_observed and any(
            current != original and (
                not binding.estimated
                or (isinstance(current[0], int) and current[1] != original[1]))
            for current, original, binding in zip(page.signature, pending.page_signature, original_bindings))
    return page


def outside_potential_page(screen):
    page = classify(screen.context, screen.image,
                    candidates=BAG_RETURN_PAGES | {"settlement"})
    if page not in (BAG_RETURN_PAGES | {"settlement"}) - {"potential"}:
        return None
    if page == "field":
        # The field HUD can also show behind an opening potential overlay.
        if not any((result := screen.context.run_recognition(node, screen.image)) and result.hit
                   for node in ("星塔_神经网络_恢复自动前进", "星塔_神经网络_暂停自动前进")):
            return None
    return BY_NAME[page].node


def finish_potential_take(screen, pending, *, confirm_selection):
    """Provide page evidence for the Pipeline's Take action and its one retry."""
    pending.evidence.pop("take_confirmation", None)
    original = None
    absent_frames, incomplete_frames = 0, 0
    page_left = False
    previous, consecutive = None, 0
    confirmation = None

    def take_box(image):
        nonlocal original
        screen.image = image
        page = read_potential_take_page(screen, pending, before_take=True)
        if page.signature == pending.page_signature and page.selected_index == pending.potential.index:
            original = page
            return page.button
        return None

    def observed(image):
        nonlocal absent_frames, incomplete_frames, page_left
        screen.image = image
        buttons = screen.get_select_button()
        outside = None if buttons else outside_potential_page(screen)
        page = (PotentialTakePage() if outside is not None else
                read_potential_take_page(screen, pending, buttons=buttons, allow_unselected=True))
        absent_frames = 0 if page.visible else absent_frames + 1
        page_left = page_left or absent_frames >= 2
        if outside is not None:
            return outside, None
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
        return None

    def confirmed(image):
        nonlocal previous, consecutive, confirmation
        if original is None:
            return None
        result = observed(image)
        consecutive = consecutive + 1 if result is not None and result == previous else int(result is not None)
        previous = result
        if consecutive >= 2:
            confirmation = result[0]
            return OBSERVED
        return None

    def retry_target(image):
        screen.image = image
        if original is None or page_left or absent_frames:
            return None
        buttons = screen.get_select_button()
        if len(buttons) != 1:
            return None
        page = read_potential_take_page(screen, pending, buttons=buttons, check_offer=True)
        same = ((page.identity_observed or (page.same_inferred_offer and page.titles == original.titles))
                and page.signature == pending.page_signature and page.selected_index == pending.potential.index)
        return buttons[0] if same else None

    def retry(image):
        nonlocal previous, consecutive
        box = retry_target(image)
        if box is not None:
            previous, consecutive = None, 0
        return box

    observers = {
        POTENTIAL_NODE + "拿走": take_box,
        POTENTIAL_NODE + "确认拿走": confirmed,
        POTENTIAL_NODE + "拿走补点等待": retry_target,
        POTENTIAL_NODE + "拿走补点": retry,
    }
    selected_recorded = False

    def selection_page(image):
        screen.image = image
        return read_potential_take_page(screen, pending, allow_unselected=True, before_take=True)

    def selected(image):
        nonlocal selected_recorded

        def selection_matches():
            page = selection_page(image)
            return page.signature == pending.page_signature and page.selected_index == pending.potential.index

        if not selected_recorded:
            selected_recorded = confirm_selection(selection_matches)
            return OBSERVED if selected_recorded else None
        return OBSERVED if selection_matches() else None

    def select_box(image):
        page = selection_page(image)
        if page.signature == pending.page_signature and page.selected_index != pending.potential.index:
            card = pending.potential
            return list(card.core_potential_name_roi if card.core else card.general_potential_name_roi)
        return None

    observers.update({POTENTIAL_NODE + "确认选中": selected,
                      POTENTIAL_NODE + "点击选中": select_box,
                      POTENTIAL_NODE + "选中补点等待": select_box,
                      POTENTIAL_NODE + "选中补点": select_box})
    task = Interactor.run_observed_task(screen.context, POTENTIAL_NODE + "选中",
        {name: with_frame_context(screen, observer) for name, observer in observers.items()})
    if screen.context.tasker.stopping:
        return False
    if confirmation is None or not task or not task.status.succeeded:
        pending.evidence["pipeline_failure"] = dict(failed_pipeline_step(screen.context, task),
            selection_confirmed=selected_recorded, transition_confirmed=confirmation is not None,
            page_left=page_left, absent_frames=absent_frames)
        return False
    pending.evidence["take_confirmation"] = confirmation
    return True
