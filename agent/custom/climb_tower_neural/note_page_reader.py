"""Collect OCR evidence from start, result and settlement pages."""
from .image_ops import normalize_image
from .note_ocr import locate_inventory_bar, read_inventory, retain_read_conflicts
from .note_setup_reader import read_setup, read_settlement
from .pages import BY_NAME
from .ui_flow import read_until


INVENTORY_ANCHORS = {"result": BY_NAME["note_confirm"].node, "event": BY_NAME["event"].node}


def read_starting_supply(context, image, node, logger):
    """Read supply while the start-button recognition identifies this page."""
    observed = None

    def observe(context, frame):
        nonlocal observed
        image = normalize_image(frame)
        try:
            current = read_setup(context, image)
        except Exception:
            logger.debug("Starting note supply read failed", exc_info=True)
            return None
        if observed and observed["conflicts"]:
            supply = retain_read_conflicts(
                dict(counts=observed["starting_supply"], readings=observed["readings"],
                     conflicts=observed["conflicts"]),
                dict(counts=current["starting_supply"], readings=current["readings"],
                     conflicts=current["conflicts"], complete=current["supply_complete"]))
            current.update(starting_supply=supply["counts"], readings=supply["readings"],
                           conflicts=supply["conflicts"], supply_complete=False, complete=False)
        observed = current
        return observed if observed["supply_complete"] else None

    read_until(context, observe, initial_image=image, anchor=node)
    if observed is None:
        observed = dict(starting_supply={}, readings=[], conflicts=[],
                        complete=False, supply_complete=False)
    return observed


def _missing_bar():
    return dict(bar_present=False, bar_reason="inventory_frame_unavailable", complete=False)


def read_inventory_page(context, image, layout, visible_melodies, logger):
    """Read the inventory while the original result or event anchor remains visible."""
    observation = None

    def observe(context, frame):
        nonlocal observation
        frame = normalize_image(frame)
        try:
            current = read_inventory(context, frame, layout)
        except Exception:
            logger.debug("Note bar read failed", exc_info=True)
            current = dict(locate_inventory_bar(context, frame, layout), counts={}, complete=False,
                readings=[], missing=list(visible_melodies), incomplete=[], conflicts=[])
        # Some events and rewards have no inventory bar. Only retry a partial read.
        first = observation is None
        observation = retain_read_conflicts(observation, current)
        if observation["complete"] or (first and not observation.get("bar_present")):
            return True

    read_until(context, observe, initial_image=image, anchor=INVENTORY_ANCHORS[layout])
    return observation or _missing_bar()


def read_settlement_page(context, image, order):
    """Confirm settlement using both the inventory tab and score evidence."""
    # A missed tab switch leaves the potential list at these same ROIs.
    # Without the skill-page inventory, those words/digits are not results.
    inventory = actual = None

    def observe(context, frame):
        nonlocal inventory, actual
        image = normalize_image(frame)
        inventory = retain_read_conflicts(inventory, read_inventory(context, image, "settlement"))
        actual = read_settlement(context, image, order) if inventory.get("bar_present") else None
        if inventory["complete"] and actual and actual["complete"]:
            return True

    read_until(context, observe, initial_image=image, anchor=BY_NAME["settlement"].node)
    if actual is None:
        actual = dict(actual_concertos=[], score=None, complete=False, reason="settlement_page_not_confirmed")
    return inventory or _missing_bar(), actual
