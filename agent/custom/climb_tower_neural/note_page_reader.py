"""Collect OCR evidence from start, result and settlement pages."""
from dataclasses import dataclass

from .note_ocr import locate_inventory_bar, normalize_image, read_inventory, retain_read_conflicts
from .note_setup_reader import read_setup, read_settlement
from .ui_flow import read_until


@dataclass(frozen=True)
class PreparedNoteStart:
    setup: dict | None


def page_image(image):
    return image if image.shape[:2] == (720, 1280) else normalize_image(image)


def read_starting_supply(context, image, node, logger):
    """Read supply while the start-button recognition identifies this page."""
    image = page_image(image)
    observed, first = None, True

    def observe(context, frame):
        nonlocal observed, first
        if not first:
            button = context.run_recognition(node, frame)
            if not button or not button.hit:
                return None
        first = False
        normalized = page_image(frame)
        try:
            current = read_setup(context, normalized)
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
            current["raw"] = dict(current.get("raw", {}), starting_supply=current["readings"])
        observed = current
        return observed if observed["supply_complete"] else None

    read_until(context, observe, initial_image=image)
    if observed is None:
        observed = dict(starting_supply={}, readings=[], conflicts=[],
                        complete=False, supply_complete=False)
    return observed


def read_inventory_page(context, image, layout, observation, visible_melodies, logger):
    """Read the inventory while the original result or event anchor remains visible."""
    image = page_image(image)
    supplied = observation is not None

    def read_page(context, image, layout):
        try:
            return read_inventory(context, image, layout)
        except Exception:
            logger.debug("Note bar read failed", exc_info=True)
            return dict(locate_inventory_bar(context, image, layout), counts={}, complete=False,
                readings=[], missing=list(visible_melodies), incomplete=[], conflicts=[])
    observation = observation or read_page(context, image, layout)
    anchors = {"result": "星塔_点击空白处关闭_agent", "event": "星塔_节点_进入对话选择_agent"}
    if (observation.get("bar_present") and layout in anchors
            and not supplied and not observation["complete"]):
        def observe(context, frame):
            nonlocal image, observation
            anchor = context.run_recognition(anchors[layout], frame)
            if not anchor or not anchor.hit:
                return None
            image = page_image(frame)
            current = read_page(context, image, layout)
            observation = retain_read_conflicts(observation, current)
            if observation.get("bar_present") and observation["complete"]:
                return True

        read_until(context, observe)
    return observation


def read_settlement_page(context, image, order):
    """Confirm settlement using both the inventory tab and score evidence."""
    image = page_image(image)
    # A missed tab switch leaves the potential list at these same ROIs.
    # Without the skill-page inventory, those words/digits are not results.
    inventory = None
    actual = None
    first = True

    def observe(context, frame):
        nonlocal image, inventory, actual, first
        if not first:
            ready = context.run_recognition("星塔_记录界面_读取数值_agent", frame)
            if not ready or not ready.hit:
                return None
        image = page_image(frame)
        current = read_inventory(context, image, "settlement")
        first = False
        inventory = retain_read_conflicts(inventory, current)
        actual = (read_settlement(context, image, order) if inventory.get("bar_present") else
            dict(actual_concertos=[], score=None, score_raw=[], complete=False,
                 reason="settlement_page_not_confirmed"))
        if inventory["complete"] and actual["complete"]:
            return True

    read_until(context, observe, initial_image=image)
    return image, inventory, actual
