"""Read visible note inventories using Maa's existing icon and OCR resources.

Inputs are client-area images, normalized to the pipeline's 1280 x 720 space.
Only the complete inventory bar is read; other page content is excluded.
"""
from collections import defaultdict
import json
import re
from statistics import median

import numpy as np

from .image_ops import (
    bgr_to_gray, gray_to_bgr, in_range, laplacian_variance,
    resize_cubic_for_roi, resize_linear,
)
from .paths import data_path
from .note_catalog import COMMON_MELODIES, MELODIES, tower_from_melodies, visible_melodies_for_tower


ICON_NODE = "星塔_背包_识别音符_agent"
COUNT_NODE = "星塔_背包_识别音符数量_agent"
TEXT_NODE = "NoteOCR_Text"
BAG_COUNT_NODE = "星塔_音符采集_背包数量"
CONCERTO_LEVEL_NODE = "星塔_音符采集_协奏等级"


OCR_RULES = json.loads(data_path("note_ocr_rules.json").read_text(encoding="utf-8"))
# Regions describe layouts, while individual digits remain anchored to icons.
INVENTORY_RULES = OCR_RULES["inventory"]
INVENTORY_REGIONS = {key: tuple(value) for key, value in INVENTORY_RULES["regions"].items()}


def text_rules(context, node):
    """Patterns the active region's resource gives for interpreting this node's text."""
    return context.get_node_data(node)["attach"]["text_rules"]


def retain_read_conflicts(previous, current):
    """Keep explicit conflicts when rereading the same unchanged page."""
    conflicts = set((previous or {}).get("conflicts", ()))
    if not conflicts:
        return current
    current = dict(current, counts=dict(current["counts"]), readings=list(current["readings"]))
    for row in previous.get("readings", ()):
        if row.get("melody") in conflicts and row not in current["readings"]:
            current["readings"].append(row)
    current["conflicts"] = sorted(conflicts | set(current.get("conflicts", ())))
    for melody in current["conflicts"]:
        current["counts"][melody] = None
    current["complete"] = False
    return current


def _records(detail):
    if not detail:
        return []
    return [
        {"box": list(item.box), "score": float(item.score),
         **({"text": item.text} if hasattr(item, "text") else {})}
        for item in detail.all_results
    ]


def valid_text(record, minimum=None):
    minimum = OCR_RULES["ocr"]["threshold"] if minimum is None else minimum
    return record.get("detection_complete", True) and record["score"] >= minimum


def read_text(context, image, roi, only_rec=False, expected=(), *, node=TEXT_NODE):
    params = {"roi": list(roi), "only_rec": only_rec,
              "threshold": OCR_RULES["ocr"]["threshold"], "replace": []}
    if expected or node in (TEXT_NODE, COUNT_NODE):
        params["expected"] = list(expected)
    if node == COUNT_NODE:
        # The upstream node normally offsets an icon box. A crop is already the digit region.
        params["roi_offset"] = [0, 0, 0, 0]
    detail = context.run_recognition(node, image, {
        node: {"recognition": {"type": "OCR", "param": params}},
    })
    records = _records(detail)
    if not only_rec:
        for record in records:
            if tuple(record["box"]) == tuple(roi):
                record.update(detection_complete=False, reason="ocr_detection_fallback")
    return records


def read_number_crop(context, image, roi, *, node=TEXT_NODE):
    """Send only the digit strip to Maa, preserving the frame coordinates of the reading."""
    x, y, width, height = roi
    crop = np.ascontiguousarray(image[y:y + height, x:x + width])
    rows = read_text(context, crop, (0, 0, crop.shape[1], crop.shape[0]), only_rec=True, node=node)
    return [dict(row, box=list(roi)) for row in rows]


def _overlaps(first, second):
    x, y, width, height = first
    a, b, w, h = second
    area = max(0, min(x + width, a + w) - max(x, a)) * max(
        0, min(y + height, b + h) - max(y, b))
    return area > OCR_RULES["icons"]["overlap_fraction"] * min(width * height, w * h)


def find_icons(context, image, roi, scales=None, threshold=None, melodies=MELODIES):
    """Use the official templates at explicit image scales, keeping all hits."""
    scales = OCR_RULES["icons"]["default_scales"] if scales is None else scales
    threshold = OCR_RULES["icons"]["default_threshold"] if threshold is None else threshold
    found = []
    for scale in scales:
        if context.tasker.stopping:
            break
        scaled_roi = [round(value * scale) for value in roi]
        scaled = resize_cubic_for_roi(image, scaled_roi, scale=scale)
        left, top, width, height = scaled_roi
        for melody in melodies:
            if context.tasker.stopping:
                break
            detail = context.run_recognition(ICON_NODE, scaled, {
                ICON_NODE: {"recognition": {"param": {
                    "template": [OCR_RULES["icons"]["template"].format(melody=melody)],
                    "roi": [0, 0, width, height], "threshold": threshold,
                    "green_mask": True, "order_by": "Score",
                }}},
            })
            for hit in _records(detail):
                if hit["score"] < threshold:
                    continue
                # Restore the scaled frame origin before rounding the box back to client coordinates.
                x, y, w, h = hit["box"]
                hit["box"] = [round(value / scale) for value in (left + x, top + y, w, h)]
                found.append({"melody": melody, **hit})
    unique = []
    for hit in sorted(found, key=lambda item: item["score"], reverse=True):
        if not any(_overlaps(hit["box"], item["box"]) for item in unique):
            unique.append(hit)
    return sorted(unique, key=lambda item: (item["box"][1], item["box"][0]))


def numeric_values(records, pattern="count_pattern"):
    """A note with a preset target shows held/target; only the held count is returned."""
    matches = (re.fullmatch(OCR_RULES["ocr"][pattern], item.get("text", "")) for item in records
               if valid_text(item, OCR_RULES["ocr"]["numeric_confidence"]))
    return {int(match[1]) for match in matches if match}


def _white_glyph_image(image, roi):
    """Isolate the count glyphs for the small-number retry. A count below its target is red."""
    left, top, width, height = roi
    crop = image[top:top + height, left:left + width]
    rules = OCR_RULES["white_glyphs"]
    white = in_range(crop, rules["lower"], rules["upper"]) | in_range(crop, rules["red_lower"], rules["red_upper"])
    rows, columns = white.nonzero()
    if not rows.size:
        return None
    glyph_mask = white[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    border, scale = rules["border"], rules["scale"]
    glyphs = np.pad((~glyph_mask).astype(np.uint8) * 255, border, constant_values=255)
    return gray_to_bgr(resize_linear(glyphs, scale=scale))


def confirm_count(image, roi, records, read):
    """Return the one count these records agree on, adding a read of the isolated digits if needed."""
    values = numeric_values(records)
    if len(values) != 1 and (glyphs := _white_glyph_image(image, roi)) is not None:
        retried = [dict(row, box=list(roi)) for row in read(glyphs)]
        records.extend(retried)
        values |= numeric_values(retried)
    return next(iter(values)) if len(values) == 1 else None


def _locate_inventory_bar(image, icons, visible_melodies, *, append_elements=False):
    """Require the ordered, evenly spaced row before looking for digits."""
    slots = {melody: index for index, melody in enumerate(visible_melodies)}
    candidates = [item for item in icons if item["melody"] in slots]
    evidence = {"candidates": icons, "expected_order": list(visible_melodies),
                "configured_elements": list(visible_melodies[7:])}
    if len(slots) != 9:
        return [], "tower_not_selected", evidence

    def center(item):
        x, y, width, height = item["box"]
        return x + width / 2, y + height / 2

    rules = INVENTORY_RULES
    anchors = [item for item in candidates if item["score"] >= rules["anchor_threshold"]]
    best = None
    # Maa's element selection determines membership, not the UI's last-slot order.
    configured = tuple(visible_melodies)
    for order in (configured, configured[:7] + configured[7:][::-1]):
        slots = {melody: index for index, melody in enumerate(order)}
        for first in anchors:
            a = slots[first["melody"]]
            ax, ay = center(first)
            for last in anchors:
                b = slots[last["melody"]]
                bx, by = center(last)
                if b <= a or abs(ay - by) > rules["y_tolerance"]:
                    continue
                spacing = (bx - ax) / (b - a)
                if not rules["spacing_range"][0] <= spacing <= rules["spacing_range"][1]:
                    continue
                origin, row_y = ax - a * spacing, (ay + by) / 2
                matched = {}
                for item in candidates:
                    index = slots[item["melody"]]
                    cx, cy = center(item)
                    if (abs(cx - origin - index * spacing) > rules["x_tolerance"]
                            or abs(cy - row_y) > rules["y_tolerance"]):
                        continue
                    if index not in matched or item["score"] > matched[index]["score"]:
                        matched[index] = item
                trusted = [index for index, item in matched.items() if item["score"] >= rules["anchor_threshold"]]
                if (len(trusted) < rules["minimum_anchors"]
                        or max(trusted) - min(trusted) < rules["minimum_anchor_span"]):
                    continue
                rank = (len(trusted), len(matched), sum(item["score"] for item in matched.values()))
                if best is None or rank > best[0]:
                    best = rank, matched, origin, row_y, spacing
    if best is None:
        return [], "no_ordered_inventory_row", evidence

    _, matched, origin, row_y, spacing = best
    if append_elements:
        # Build records append other held elements after the tower's nine
        # notes. Their identities come from the actual icons at those slots.
        extra = [item for item in icons if item["melody"] not in visible_melodies]
        used = set(visible_melodies)
        for item in sorted(extra, key=lambda item: item["score"], reverse=True):
            cx, cy = center(item)
            index = round((cx - origin) / spacing)
            if (9 <= index < len(MELODIES) and index not in matched and item["melody"] not in used
                    and abs(cx - origin - index * spacing) <= rules["x_tolerance"]
                    and abs(cy - row_y) <= rules["y_tolerance"]):
                matched[index] = item
                used.add(item["melody"])
    row_length = max(9, max(matched) + 1)
    quality = []
    for index, item in sorted(matched.items()):
        x, y, width, height = item["box"]
        gray = bgr_to_gray(image[y:y + height, x:x + width])
        quality.append({"slot": index, "white_level": float(np.percentile(gray, rules["white_percentile"])),
                        "detail": laplacian_variance(gray)})
    evidence.update(origin_x=origin, row_y=row_y, spacing=spacing,
                    matched_slots=sorted(matched), icon_quality=quality,
                    observed_order=[matched[index]["melody"] if index in matched else None
                                    for index in range(row_length)])
    # Native page waits settle animations before capture. These measurements
    # only reject a severely dimmed or blurred inventory row.
    if (median(item["white_level"] for item in quality) < rules["minimum_white"]
            or median(item["detail"] for item in quality) < rules["minimum_detail"]):
        return [], "inventory_row_not_clear", evidence
    return [matched[index] for index in sorted(matched)], "clear_ordered_inventory_row", evidence


def _read_count(context, image, icon, layout):
    # Use the upstream count node with an icon-relative ROI.
    # Settlement icons vary slightly in vertical alignment. Keep the digit's
    # upper strokes inside the ROI for every icon in that row.
    offset = INVENTORY_RULES["settlement_count_offset" if layout == "settlement" else "count_offset"]

    x, y, width, height = icon["box"]
    roi = [max(0, x + offset[0]), y + offset[1], width + offset[2], height + offset[3]]
    records = read_number_crop(context, image, roi, node=COUNT_NODE)
    count = confirm_count(image, roi, records, lambda glyphs: read_text(
        context, glyphs, (0, 0, glyphs.shape[1], glyphs.shape[0]), only_rec=True, node=COUNT_NODE))
    return count, records


def configured_tower_melodies(context):
    node = context.get_node_data("星塔_属性塔选择_agent") or {}
    return tuple(node.get("attach", {}).get("active_melodies", ()))


def locate_inventory_bar(context, image, layout, *, tower=None, scales=None):
    """Locate a clear note inventory row without reading its count digits."""
    visible_melodies = ()
    if tower is not None:
        visible_melodies = visible_melodies_for_tower(tower)
    else:
        elements = configured_tower_melodies(context)
        if elements:
            tower = tower_from_melodies(elements)
            visible_melodies = visible_melodies_for_tower(tower) if tower else COMMON_MELODIES + elements
    icons = []
    region = INVENTORY_REGIONS.get(layout)
    bar_reason, bar_evidence, bar_present = "unsupported_layout", {}, False
    if region and visible_melodies:
        append_elements = layout == "settlement"
        candidates = find_icons(context, image, region, scales=scales or INVENTORY_RULES["icon_scales"],
                                threshold=INVENTORY_RULES["icon_threshold"],
                                melodies=MELODIES if append_elements else visible_melodies)
        icons, bar_reason, bar_evidence = _locate_inventory_bar(image, candidates, visible_melodies,
                                                              append_elements=append_elements)
        bar_present = bool(icons)
    elif region:
        bar_reason = "tower_not_selected"
    return dict(tower=tower, visible_melodies=visible_melodies, icons=icons,
                bar_present=bar_present, bar_reason=bar_reason, bar_evidence=bar_evidence)


def read_inventory(context, image, layout, *, tower=None):
    """Return counts, independent readings, and explicit missing/conflict states.

    Tower/UI metadata selects visible identities, never count values.
    Unshown types remain unknown; no missing value is converted to zero.
    """
    if layout == "bag":
        # The bag normally shows the native-size templates. Trust this pass only when
        # every ordered slot anchors independently and all of its digits are readable.
        bar = locate_inventory_bar(context, image, layout, tower=tower, scales=OCR_RULES["icons"]["default_scales"])
        if (bar["bar_present"] and len(bar["icons"]) == len(bar["visible_melodies"])
                and all(icon["score"] >= INVENTORY_RULES["anchor_threshold"] for icon in bar["icons"])):
            result = _read_bar_counts(context, image, layout, bar)
            if result["complete"] or result["conflicts"]:
                return result
    bar = locate_inventory_bar(context, image, layout, tower=tower)
    return _read_bar_counts(context, image, layout, bar)


def _read_bar_counts(context, image, layout, bar):
    visible_melodies, icons = bar["visible_melodies"], bar["icons"]
    readings = []
    for icon in icons:
        if context.tasker.stopping:
            break
        current, raw = _read_count(context, image, icon, layout)
        values = numeric_values(raw)
        readings.append({"melody": icon["melody"], "source": "inventory",
                         "current": current, "raw": raw, "box": icon["box"],
                         "icon_score": icon["score"],
                         "conflicting_values": sorted(values) if len(values) > 1 else []})
    if layout == "settlement" and bar["bar_present"]:
        visible_melodies = tuple(dict.fromkeys((*visible_melodies, *(item["melody"] for item in icons))))
        for slot, melody in enumerate(bar["bar_evidence"]["observed_order"]):
            if slot >= 9 and melody is None:
                readings.append(dict(melody=None, current=None, source="inventory",
                                     raw=[], slot=slot, reason="unresolved_inventory_slot"))
    result = combine_readings(readings, layout, visible_melodies)
    result.update({key: bar[key] for key in ("tower", "bar_present", "bar_reason", "bar_evidence")})
    result["complete"] = bar["bar_present"] and result["complete"]
    return result


def combine_readings(readings, layout, visible_melodies=()):
    """Reconcile independent current values without borrowing other semantics."""
    by_melody = defaultdict(list)
    unresolved, skipped = [], []
    for reading in readings:
        if reading.get("kind") == "skipped":
            (skipped if reading.get("reason") and reading.get("alternative") else unresolved).append(reading)
        elif reading.get("melody") not in MELODIES:
            unresolved.append(reading)
        else:
            by_melody[reading["melody"]].append(reading)
    counts = {melody: None for melody in MELODIES}
    conflicts, incomplete, cross_checked = [], [], []
    for melody, items in by_melody.items():
        values = {item["current"] for item in items if item["current"] is not None}
        if len(values) > 1 or any(item.get("conflicting_values") for item in items):
            conflicts.append(melody)
        elif not values:
            incomplete.append(melody)
        else:
            # An empty duplicate is not evidence against a uniquely observed count.
            counts[melody] = next(iter(values))
            if len({item["source"] for item in items if item["current"] is not None}) > 1:
                cross_checked.append(melody)
    missing = [melody for melody in visible_melodies if counts[melody] is None]
    return {"layout": layout, "counts": counts, "readings": readings,
            "scope_melodies": list(visible_melodies),
            "conflicts": conflicts, "incomplete": incomplete, "missing": missing,
            "unresolved_regions": unresolved,
            "skipped_regions": skipped,
            "cross_checked": cross_checked,
            "complete": bool(INVENTORY_REGIONS.get(layout)) and bool(visible_melodies)
                        and not (missing or conflicts or incomplete or unresolved)}
