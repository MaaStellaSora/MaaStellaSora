"""Read a bag card's title, rarity, level and recommended level."""
from dataclasses import dataclass, field
import json
import re

import numpy as np

from .bag_preset_image import detail_recommended, inside, rarity_from_background, selected_card
from .critic.rules import MAX_POTENTIAL_LEVEL
from .image_ops import connected_components, gray_to_bgr, resize_cubic
from .name_matching import clean_name
from .note_ocr import read_text, valid_text
from .ocr_number import assess_amount
from .paths import data_path


TEXT_RULES = json.loads(data_path("bag_preset_rules.json").read_text(encoding="utf-8"))
UNACQUIRED = re.compile(TEXT_RULES["unacquired_pattern"])
CLEAR_NAME_SCORE = .98
DETAIL_TITLE_ROI = (974, 317, 272, 49)


def read_detail_title(context, image):
    rows = read_text(context, image, DETAIL_TITLE_ROI)
    return rows[0]["text"].strip() if len(rows) == 1 and valid_text(rows[0], CLEAR_NAME_SCORE) else ""


def _text_lines(rows):
    lines = []
    for row in sorted(rows, key=lambda item: (item["box"][1], item["box"][0])):
        if not lines or abs(row["box"][1] - lines[-1][0]["box"][1]) > 9:
            lines.append([row])
        else:
            lines[-1].append(row)
    return lines


def join_title(rows):
    return "".join("".join(row["text"] for row in sorted(line, key=lambda item: item["box"][0]))
                   for line in _text_lines(rows))


def _unacquired(image, box, texts):
    x, y, width, _ = box
    badge = (x + 5, y + 76, width - 10, 36)
    if any(UNACQUIRED.search(clean_name(row["text"])) for row in texts if inside(row, badge)):
        return True
    # The unacquired badge is a dark blue capsule, independently of the
    # darkened artwork and the green four-corner selection frame.
    crop = image[y + 85:y + 102, x + 22:x + width - 20].astype(np.int16)
    blue = ((crop[:, :, 0] > crop[:, :, 1] + 12) & (crop[:, :, 1] > crop[:, :, 2] + 8)
            & (crop[:, :, 0] < 150) & (crop[:, :, 2] < 100))
    return bool(blue.size and blue.mean() > .48)


def _reflow_name(crop):
    """Put two visible title lines side by side without changing their pixels.

    A lone trailing kana is unreliable when recognized on its own. Recognize
    it together with the preceding line, while retaining both source regions.
    The bottom card outline and the green selection corners are excluded.
    """
    title = crop[:33, 3:-3]
    pixels = title.astype(np.int16)
    ink = ((pixels[:, :, 0] > pixels[:, :, 2] + 10)
           & (pixels[:, :, 0] > pixels[:, :, 1] + 2)
           & (pixels[:, :, 0] < 120) & (pixels[:, :, 1] < 100)
           & (pixels[:, :, 2] < 70))
    # Acquired cards use neutral dark lettering with a white outline on a
    # bright color band; unacquired cards use blue lettering on gray.
    if not ink.any():
        ink = pixels.max(axis=2) < 145
    # The title crop can overlap a badge above or the card outline below.
    # Their wide clipped components and thin clipped lower corners are
    # artwork, not another text line.
    labels, components = connected_components(ink)
    for blob in components:
        top, width, height = blob.top, blob.width, blob.height
        if ((width >= ink.shape[1] * .5 and (top <= 1 or top + height >= ink.shape[0] - 1))
                or (height <= 2 and top + height == ink.shape[0])):
            ink[labels == blob.label] = False
    projection = ink.sum(axis=1)
    gaps = [y for y in range(12, 25) if projection[y] == 0
            and projection[:y].sum() > 40 and projection[y + 1:].sum() > 2]
    if not gaps:
        return None
    split = round(float(np.median(gaps)))
    lines, regions = [], []
    for top, bottom in ((0, split), (split, 33)):
        _, xx = np.where(ink[top:bottom])
        if not len(xx):
            return None
        left, right = max(0, int(xx.min()) - 3), min(title.shape[1], int(xx.max()) + 4)
        lines.append(title[top:bottom, left:right])
        regions.append([left + 3, top, right - left, bottom - top])
    strips = []
    height = max(line.shape[0] for line in lines) + 4
    for line in lines:
        strip = np.full((height, line.shape[1], 3), 255, dtype=np.uint8)
        strip[height - line.shape[0]:] = line
        strips.append(strip)
    return np.concatenate(strips, axis=1), regions


def _digit(context, image, box, maximum):
    x, y, width, height = box
    crop = resize_cubic(image[y:y + height, x:x + width], scale=3)
    pattern = TEXT_RULES["single_digit_pattern"].format(maximum=maximum)
    rows = read_text(context, crop, (0, 0, width * 3, height * 3), only_rec=True, expected=(pattern,))
    value, _, _ = assess_amount(
        (row["text"] for row in rows if row["score"] >= .8
         and re.fullmatch(pattern, row["text"])),
        ((row["text"], row["score"]) for row in rows))
    return value if value is not None and 0 <= value <= maximum else None


@dataclass
class BagCard:
    index: int
    rarity: str = ""
    level: int | None = None
    target: int | None = None
    seen: bool = False
    readings: list = field(default_factory=list)
    crop: np.ndarray | None = None
    confirmed_name: str | None = None
    name_deferred: bool = False

    def name(self):
        if self.confirmed_name is not None:
            return self.confirmed_name, True
        return self.readings[0]["text"] if self.readings else "", False

    def missing(self, *, provisional=False):
        name, confirmed = self.name()
        return [name for name, complete in (
            ("rarity", self.rarity != ""),
            ("level", self.level is not None),
            ("target_level", self.target is not None),
            ("name", confirmed or self.name_deferred or (provisional and bool(clean_name(name))))) if not complete]

    def add_name(self, rows, *, frame=None):
        """Keep a title reading; one taken from a whole page also carries its frame."""
        name = join_title(rows)
        if clean_name(name) and not UNACQUIRED.search(clean_name(name)):
            self.readings.append(dict(text=name, score=min(row["score"] for row in rows), frame=frame, fragments=rows))

    def page_readings(self):
        return [row for row in self.readings if row["frame"] is not None and row["score"] >= .85]

    def confirm_name(self, context):
        """Read original title lines; transformations only fill unread parts."""
        if self.confirmed_name is not None:
            return
        height, width = self.crop.shape[:2]
        whole = [0, 0, width, height]
        reflowed = _reflow_name(self.crop)
        regions = reflowed[1] if reflowed else [[0, 0, width, 33]]
        originals = [row for row in self.page_readings()
                     if len(_text_lines(row["fragments"])) == len(regions)
                     and (len(regions) == 1 or all(len(clean_name(join_title(line), keep_long_vowel=True)) > 1
                          for line in _text_lines(row["fragments"])))]
        clear_originals = [row for row in originals if row["score"] >= CLEAR_NAME_SCORE]
        originals = clear_originals or originals
        if len({clean_name(row["text"], keep_long_vowel=True) for row in originals}) > 1:
            return
        if clear_originals or len({row["frame"] for row in originals}) >= 2:
            self.confirmed_name = originals[0]["text"]
            return
        lines = {}
        for scale in (1, 2):
            crop = resize_cubic(self.crop, scale=scale)
            rows = read_text(context, crop, (0, 0, crop.shape[1], crop.shape[0]))
            for row in rows:
                row["box"] = [round(value / scale) for value in row["box"]]
            self.add_name(rows)
            if len(regions) == 1 and not (scale == 1 and rows
                    and all(row["score"] >= CLEAR_NAME_SCORE for row in rows)):
                located = [row["box"] for row in rows if row["box"] != whole]
                if located:
                    left = max(0, min(box[0] for box in located) - 2)
                    top = max(0, min(box[1] for box in located) - 2)
                    right = min(width, max(box[0] + box[2] for box in located) + 2)
                    bottom = min(height, max(box[1] + box[3] for box in located) + 2)
                    rows = read_text(context, self.crop, (left, top, right - left, bottom - top), only_rec=True)
                    self.add_name(rows)
            for index, region in enumerate(regions):
                if index in lines:
                    continue
                fragments = [row for row in rows if inside(row, region)
                    and row["box"] != whole
                    and (len(regions) == 1 or (row["box"][1] >= region[1] - 2
                        and row["box"][1] + row["box"][3] <= region[1] + region[3] + 2))]
                # A partial line may be readable yet still contain a small
                # kana error. Only a clear fragment can constrain the later
                # whole-title read; complete fields retain their own gate.
                minimum = CLEAR_NAME_SCORE if len(regions) > 1 else .85
                if (fragments and all(row["score"] >= minimum for row in fragments)
                        and (len(regions) == 1 or len(clean_name(join_title(fragments), keep_long_vowel=True)) > 1)):
                    lines[index] = join_title(fragments)
            if len(lines) == len(regions):
                self.confirmed_name = "".join(lines[index] for index in range(len(regions)))
                return

        # A wrapped trailing kana can remain unreadable alone. Reflow the
        # original pixels once, retaining every already clear line verbatim.
        strip = reflowed[0] if reflowed else self.crop
        if reflowed and self.level and not lines:
            ink = np.where(strip.max(axis=2) < 205, 0, 255).astype(np.uint8)
            strip = gray_to_bgr(ink)
        crop = resize_cubic(strip, scale=3)
        rows = read_text(context, crop, (0, 0, crop.shape[1], crop.shape[0]), only_rec=True)
        self.add_name(rows)
        name = join_title(rows)
        key = clean_name(name, keep_long_vowel=True)
        kept = {index: clean_name(line, keep_long_vowel=True) for index, line in lines.items()}
        if (rows and all(row["score"] >= .85 for row in rows)
                and key.startswith(kept.get(0, "")) and key.endswith(kept.get(1, ""))
                and len(key) > sum(map(len, kept.values()))):
            self.confirmed_name = name

    def read_state(self, context, image, box, texts, thumbs, *, first_member):
        """Read the card artwork and fill any missing number; False means the rarity is unclear."""
        self.seen = True
        left, top, _, _ = box
        if not self.rarity:
            self.rarity = rarity_from_background(image, box) or ""
            if not self.rarity:
                return False
        core = self.rarity == "core"
        if self.level is None:
            if _unacquired(image, box, texts):
                self.level = 0
            elif core:
                self.level = 1
            else:
                self.level = _digit(context, image, (left + 6, top + 2, 29, 26), MAX_POTENTIAL_LEVEL)
        if self.target is None:
            thumb = [hit for hit in thumbs if inside(hit, (left + 69, top, 49, 40))]
            if core and first_member and self.index == 0 and selected_card(image, box):
                self.target = int(detail_recommended(context, image))
            elif core or not thumb:
                self.target = int(bool(thumb))
            else:
                tx, ty, tw, _ = max(thumb, key=lambda hit: hit["score"])["box"]
                # A recommended card never shows zero, so that digit was misread.
                self.target = _digit(context, image, (tx + tw, ty + 1, 14, 22), MAX_POTENTIAL_LEVEL) or None
        return True
