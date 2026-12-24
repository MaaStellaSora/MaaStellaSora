"""Geometry and visual evidence on normalized tower bag pages."""
from typing import NamedTuple

import numpy as np

from .image_ops import bgr_to_gray, bgr_to_hsv, connected_components, in_range, match_vertical_strip


HEADER_NODE = "星塔_背包_潜能标记_agent"
THUMB_NODE = "星塔_背包_识别推荐潜能_agent"
DETAIL_THUMB_NODE = "星塔_节点_选择潜能_识别推荐图标_agent"
LIST_BOX = (352, 95, 592, 591)
ALL_CARDS_BOX = (78, 642, 112, 43)
# The badge can straddle the detail card's upper-right corner.
DETAIL_RECOMMENDATION_BOX = (1212, 64, 60, 66)
CARD_SIZE = (118, 148)
COLUMNS = (358, 475, 593, 710, 828)
ROW_OFFSETS = (47, 211, 377, 526)
ROW_CARD_COUNTS = (5, 5, 5, 1)


def inside(row, box):
    x, y, width, height = box
    a, b, w, h = row["box"]
    return x <= a + w / 2 < x + width and y <= b + h / 2 < y + height


def matches(context, node, image, box, threshold):
    detail = context.run_recognition(node, image, {node: {"recognition": {"param": {
        "roi": list(box), "threshold": threshold, "order_by": "Vertical"}}}})
    return [dict(box=list(row.box), score=float(row.score)) for row in detail.filtered_results
            if row.score >= threshold] if detail else []


def headers(context, image):
    return matches(context, HEADER_NODE, image, (830, 80, 115, 608), .8)


SCROLL_TRACK = slice(80, 688)


def scrollbar_rows(image):
    hsv = bgr_to_hsv(image[SCROLL_TRACK, 947:954])
    return np.where(in_range(hsv, (75, 100, 90), (105, 255, 255)))[0]


def scrollbar_at_bottom(image):
    rows = scrollbar_rows(image)
    return bool(len(rows) and rows[-1] >= SCROLL_TRACK.stop - SCROLL_TRACK.start - 12)


class Knob(NamedTuple):
    center: tuple[float, float]
    right: bool


def all_cards_knob(image):
    """Locate the white knob of the All Cards switch; on the left it lists every card."""
    x, y, width, height = ALL_CARDS_BOX
    hsv = bgr_to_hsv(image[y:y + height, x:x + width])
    _, components = connected_components(in_range(hsv, (0, 0, 210), (179, 75, 255)))
    candidates = [blob for blob in components if blob.area >= height * height * .13
                  and blob.height >= height * .55]
    if not candidates:
        return None
    knob = max(candidates, key=lambda blob: blob.area)
    return Knob((x + knob.center_x, y + knob.center_y), knob.center_x > width / 2)


def collection_visible(context, image):
    if headers(context, image):
        return True
    # The scrollbar and All Cards control remain visible between character headers.
    return bool(len(scrollbar_rows(image))) and all_cards_knob(image) is not None


def selected_card(image, box):
    """Read the four green selection corners in a normalized card box."""
    x, y, width, height = box
    hsv = bgr_to_hsv(image[y:y + height, x:x + width])
    green = in_range(hsv, (25, 80, 100), (55, 255, 255))
    return all(corner.mean() >= .25 for corner in (
        green[:18, :18], green[:18, -18:], green[-18:, :18], green[-18:, -18:]))


def detail_recommended(context, image):
    """Match the existing white-thumb badge in the selected card's detail pane."""
    return bool(matches(context, DETAIL_THUMB_NODE, image, DETAIL_RECOMMENDATION_BOX, .85))


def rarity_from_background(image, box):
    """Acquired cards move forward, so read pink/rainbow/gold artwork itself."""
    x, y, width, _ = box
    hsv = bgr_to_hsv(image[y + 8:y + 74, x + 8:x + width - 8])
    hue = hsv[:, :, 0]
    colored = (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 45)
    fractions = {kind: float(np.mean(colored & band)) for kind, band in (
        ("core", (hue >= 140) & (hue <= 179)),
        ("rare", (hue >= 80) & (hue < 140)),
        ("common", (hue >= 4) & (hue <= 50)))}
    rarity = max(fractions, key=fractions.get)
    return rarity if fractions[rarity] >= .25 else None


def content_shift(previous, current):
    """Recover the actual scroll displacement from overlapping list artwork."""
    _, y, _, height = LIST_BOX
    # The final universal row has only its first card. Other columns expose
    # the animated scene through the bag, so they cannot anchor the scroll.
    x, width = COLUMNS[0], CARD_SIZE[0]
    old = bgr_to_gray(previous[y:y + height, x:x + width])
    new = bgr_to_gray(current[y:y + height, x:x + width])
    matches = []
    for top in (55, 205, 355, 455):
        strip = old[top:top + 95]
        score, found_y = match_vertical_strip(new, strip)
        matches.append((score, found_y - top))
    score, shift = max(matches)
    if score < .75:
        raise ValueError("背包潜能滚动画面未能衔接")
    return shift
