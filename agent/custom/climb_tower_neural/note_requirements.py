"""Read each concerto's held and needed note counts on the bag's skill page."""
from math import ceil
import re
import unicodedata

import numpy as np

from .image_ops import bgr_to_hsv
from .note_ocr import OCR_RULES, find_icons, read_number_crop, read_text, valid_text


RULES = OCR_RULES["requirements"]


def _fraction_values(records):
    """Keep every independently read numerator and denominator in the crop."""
    ordered = sorted((item for item in records if valid_text(item)),
                     key=lambda item: (item["box"][1], item["box"][0]))
    text = unicodedata.normalize("NFKC", " ".join(item["text"] for item in ordered))
    current, required = set(), set()
    for match in re.finditer(RULES["fraction_pattern"], text.replace("∕", "/").replace("⁄", "/")):
        if match[1] is not None:
            current.add(int(match[1]))
        required.add(int(match[2]))
    return current, required


def _fraction_count(item):
    return len(re.findall(RULES["fraction_anchor_pattern"], unicodedata.normalize("NFKC", item["text"])))


def _is_note(image, icon, anchors):
    """Accept an icon beside a fraction that shows its melody's own colour.

    Small white denominator digits and dark title glyphs can resemble
    templates after scaling, but do not contain a colored note icon.
    """
    x, y, width, height = icon["box"]
    center_y = y + height / 2
    if not any(abs(center_y - item["box"][1] - item["box"][3] / 2) <= RULES["fraction_y_tolerance"]
               and item["box"][0] - RULES["fraction_left_margin"] <= x <= item["box"][0] + item["box"][2]
               for item in anchors):
        return False
    hsv = bgr_to_hsv(image[y:y + height, x:x + width, :3])
    # Hue medians from the existing official icon templates on the 0–179 scale.
    distance = np.abs(hsv[:, :, 0].astype(np.int16) - RULES["icon_hues"][icon["melody"].removeprefix("melody_of_")])
    colored = ((hsv[:, :, 1] > RULES["icon_minimum_saturation"]) & (hsv[:, :, 2] > RULES["icon_minimum_value"])
               & (np.minimum(distance, 180 - distance) <= RULES["icon_hue_tolerance"]))
    return np.mean(colored) > RULES["icon_minimum_fraction"]


def _read_counts(context, image, icon, icons):
    x, y, width, height = icon["box"]
    center_y = y + height / 2
    next_x = min((other["box"][0] for other in icons
                  if other["box"][0] > x + width and abs(
                      other["box"][1] + other["box"][3] / 2 - center_y) < RULES["adjacent_icon_y_tolerance"]),
                 default=x + width + RULES["count_maximum_width"])
    right = min(x + width + RULES["count_maximum_width"], next_x - RULES["count_right_margin"])
    padding, offset = RULES["count_y_padding"], RULES["count_x_offset"]
    top, height = max(0, y - padding), height + padding * 2
    roi = (x + width + offset, top, max(RULES["count_minimum_width"], right - x - width - offset), height)
    raw = read_number_crop(context, image, roi)
    current, required = _fraction_values(raw)
    if not required:
        raw += read_text(context, image, roi)
        current, required = _fraction_values(raw)
    return dict(current=next(iter(current)) if len(current) == 1 else None,
                required=next(iter(required)) if len(required) == 1 else None,
                conflicting_values=sorted(current) if len(current) > 1 else [],
                conflicting_required_values=sorted(required) if len(required) > 1 else [],
                raw=raw, box=[x, top, right - x, height])


def _fraction_rows(anchors):
    """Merge overlapping search bands so each icon competes within one row."""
    x, y, width, height = RULES["region"]
    # _is_note tests the center. Keep the entire template at the smallest scale.
    half_height = ceil(OCR_RULES["icons"]["template_height"] / (2 * min(RULES["icon_scales"])))
    radius = RULES["fraction_y_tolerance"] + half_height
    rows = []
    for center in sorted(item["box"][1] + item["box"][3] // 2 for item in anchors):
        top, bottom = max(y, center - radius), min(y + height, center + radius + 1)
        if rows and top <= rows[-1][1]:
            rows[-1][1] = bottom
        else:
            rows.append([top, bottom])
    return [(x, top, width, bottom - top) for top, bottom in rows]


def _missing_fractions(item, icons):
    x, y, width, height = item["box"]
    tolerance = RULES["fraction_y_tolerance"]
    matched = sum(x - RULES["fraction_left_margin"] <= icon["box"][0] <= x + width
                  and y - tolerance <= icon["box"][1] + icon["box"][3] / 2 <= y + height + tolerance
                  for icon in icons)
    return max(0, _fraction_count(item) - matched)


def _locate_known_icons(context, image, anchors, layout):
    """Confirm the opening layout against this frame, including newly visible fractions."""
    margin = RULES["fraction_y_tolerance"]
    icons = []
    for melody, (x, y, width, height) in layout:
        # Keep the whole fraction box so a shifted icon still fits at every scale.
        region = (x - margin, y - margin, width + 2 * margin, height + 2 * margin)
        hits = find_icons(context, image, region, melodies=(melody,),
                          scales=RULES["icon_scales"], threshold=RULES["icon_threshold"])
        if len(hits) != 1 or not _is_note(image, hits[0], anchors):
            return []
        icons.append(hits[0])
    if any(_missing_fractions(item, icons) for item in anchors):
        return []
    return sorted(icons, key=lambda icon: (icon["box"][1], icon["box"][0]))


def read_requirements(context, image, *, layout=()):
    """Keep every visible position, including a fraction whose icon or counts are unreadable.

    A concerto at its maximum level shows no fraction. The 0 in each source
    is this page's region number in the stored records.
    """
    region = RULES["region"]
    anchors = [item for item in read_text(context, image, region) if valid_text(item) and _fraction_count(item)]
    if not anchors:
        return []
    icons = _locate_known_icons(context, image, anchors, layout) if layout else []
    if not icons:
        for row in _fraction_rows(anchors):
            candidates = find_icons(context, image, row, scales=RULES["icon_scales"], threshold=RULES["icon_threshold"])
            icons.extend(icon for icon in candidates if _is_note(image, icon, anchors))
    readings = []
    for index, icon in enumerate(icons):
        if context.tasker.stopping:
            return []
        readings.append(dict(melody=icon["melody"], source=f"requirement:0:{index}", kind="requirement",
                             **_read_counts(context, image, icon, icons)))
    for index, item in enumerate(anchors):
        readings.extend(dict(melody=None, source=f"requirement_unresolved:0:{index}:{missing}", kind="requirement",
                             current=None, required=None, raw=[item], box=item["box"])
                        for missing in range(_missing_fractions(item, icons)))
    return readings
