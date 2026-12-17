"""Read a bag card's title, levels and recommendation evidence."""
from dataclasses import dataclass, field
import re

import numpy as np

from .bag_navigation import TEXT_RULES
from .bag_preset_image import detail_recommended, inside, rarity_from_background, selected_card
from .critic.rules import MAX_POTENTIAL_LEVEL
from .image_ops import connected_components, gray_to_bgr, resize_cubic
from .name_matching import clean_name
from .note_ocr import read_text, valid_text
from .ocr_number import assess_amount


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
    raw = [row for row in texts if inside(row, badge)]
    if any(UNACQUIRED.search(clean_name(row["text"])) for row in raw):
        return True, raw
    # The unacquired badge is a dark blue capsule, independently of the
    # darkened artwork and the green four-corner selection frame.
    crop = image[y + 85:y + 102, x + 22:x + width - 20].astype(np.int16)
    blue = ((crop[:, :, 0] > crop[:, :, 1] + 12) & (crop[:, :, 1] > crop[:, :, 2] + 8)
            & (crop[:, :, 0] < 150) & (crop[:, :, 2] < 100))
    return bool(blue.size and blue.mean() > .48), raw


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
    rows = read_text(context, crop, (0, 0, width * 3, height * 3),
                     only_rec=True, expected=(pattern,))
    for row in rows:
        a, b, w, h = row["box"]
        row["box"] = [x + round(a / 3), y + round(b / 3), round(w / 3), round(h / 3)]
        row["source_roi"] = list(box)
    value, _, _ = assess_amount(
        (row["text"] for row in rows if row["score"] >= .8
         and re.fullmatch(pattern, row["text"])),
        ((row["text"], row["score"]) for row in rows))
    return value if value is not None and 0 <= value <= maximum else None, rows


@dataclass
class BagCard:
    rarity: str
    index: int
    readings: list = field(default_factory=list)
    levels: set = field(default_factory=set)
    targets: set = field(default_factory=set)
    rarities: set = field(default_factory=set)
    observations: list = field(default_factory=list)
    crop: object = None
    crop_box: list | None = None
    crop_frame: int = 0
    name_evidence: dict | None = None
    name_deferred: bool = False

    def name(self):
        if self.name_evidence is not None:
            return self.name_evidence["text"], True
        return self.readings[0]["text"] if self.readings else "", False

    def missing(self, *, provisional=False):
        name, confirmed = self.name()
        return [name for name, complete in (
            ("rarity", len(self.rarities) == 1),
            ("level", len(self.levels) == 1),
            ("target_level", len(self.targets) == 1),
            ("name", confirmed or self.name_deferred or (provisional and bool(clean_name(name))))) if not complete]

    def add_name(self, rows, box, source, frame):
        name = join_title(rows)
        if clean_name(name) and not UNACQUIRED.search(clean_name(name)):
            self.readings.append(dict(text=name, score=min(row["score"] for row in rows),
                box=list(box), frame=frame, source=source,
                source_roi=list(box), fragments=rows))

    def confirm_name(self, context):
        """Read original title lines; transformations only fill unread parts."""
        if self.name_evidence is not None:
            return
        x, y, width, height = self.crop_box
        reflowed = _reflow_name(self.crop)
        regions = reflowed[1] if reflowed else [[0, 0, width, 33]]
        regions = [[x + a, y + b, w, h] for a, b, w, h in regions]
        originals = [row for row in self.readings if row["source"] == "page" and row["score"] >= .85
                     and len(_text_lines(row["fragments"])) == len(regions)
                     and (len(regions) == 1 or all(len(clean_name(join_title(line), keep_long_vowel=True)) > 1
                          for line in _text_lines(row["fragments"])))]
        clear_originals = [row for row in originals if row["score"] >= CLEAR_NAME_SCORE]
        if clear_originals:
            originals = clear_originals
        keys = {clean_name(row["text"], keep_long_vowel=True) for row in originals}
        if len(keys) > 1:
            return
        if originals and (max(row["score"] for row in originals) >= CLEAR_NAME_SCORE
                          or len({row["frame"] for row in originals}) >= 2):
            self.name_evidence = dict(text=originals[0]["text"], source="clear_original_region"
                if max(row["score"] for row in originals) >= CLEAR_NAME_SCORE else "independent_original_frames",
                original_regions=[dict(frame=row["frame"], box=row["box"], fragments=row["fragments"])
                                  for row in originals])
            return
        lines = {}
        for scale in (1, 2):
            source = f"name_crop_{scale}x"
            crop = self.crop if scale == 1 else resize_cubic(self.crop, scale=scale)
            rows = read_text(context, crop, (0, 0, crop.shape[1], crop.shape[0]))
            for row in rows:
                a, b, w, h = row["box"]
                row["box"] = [x + round(a / scale), y + round(b / scale), round(w / scale), round(h / scale)]
            self.add_name(rows, self.crop_box, source, self.crop_frame)
            if len(regions) == 1 and not (scale == 1 and rows
                    and all(row["score"] >= CLEAR_NAME_SCORE for row in rows)):
                located = [row["box"] for row in rows if row["box"] != self.crop_box]
                if located:
                    left = max(x, min(box[0] for box in located) - 2)
                    top = max(y, min(box[1] for box in located) - 2)
                    right = min(x + width, max(box[0] + box[2] for box in located) + 2)
                    bottom = min(y + height, max(box[1] + box[3] for box in located) + 2)
                    rows = read_text(context, self.crop,
                        (left - x, top - y, right - left, bottom - top), only_rec=True)
                    for row in rows:
                        a, b, w, h = row["box"]
                        row["box"] = [x + a, y + b, w, h]
                        row["located_text_roi"] = [left, top, right - left, bottom - top]
                    source = f"name_line_from_{scale}x_detection"
                    self.add_name(rows, self.crop_box, source, self.crop_frame)
            for index, region in enumerate(regions):
                if index in lines:
                    continue
                fragments = [row for row in rows if inside(row, region)
                    and row["box"] != self.crop_box
                    and (len(regions) == 1 or (row["box"][1] >= region[1] - 2
                        and row["box"][1] + row["box"][3] <= region[1] + region[3] + 2))]
                # A partial line may be readable yet still contain a small
                # kana error. Only a clear fragment can constrain the later
                # whole-title read; complete fields retain their own gate.
                minimum = CLEAR_NAME_SCORE if len(regions) > 1 else .85
                if (fragments and all(row["score"] >= minimum for row in fragments)
                        and (len(regions) == 1 or len(clean_name(join_title(fragments), keep_long_vowel=True)) > 1)):
                    lines[index] = dict(text=join_title(fragments), box=region,
                        source=source, fragments=fragments)
            if len(lines) == len(regions):
                self.name_evidence = dict(text="".join(lines[index]["text"] for index in range(len(regions))),
                    source_frame=self.crop_frame, source_roi=self.crop_box,
                    source="original_title_lines", lines=[lines[index] for index in range(len(regions))])
                return

        # A wrapped trailing kana can remain unreadable alone. Reflow the
        # original pixels once, retaining every already clear line verbatim.
        strip = reflowed[0] if reflowed else self.crop
        acquired = bool(self.levels - {0})
        if reflowed and acquired and not lines:
            ink = np.where(strip.max(axis=2) < 205, 0, 255).astype(np.uint8)
            strip = gray_to_bgr(ink)
        crop = resize_cubic(strip, scale=3)
        rows = read_text(context, crop, (0, 0, crop.shape[1], crop.shape[0]), only_rec=True)
        source = "name_lines_3x" if reflowed else "name_line_3x"
        for row in rows:
            row["attempt_box"] = row["box"]
            row["box"] = list(self.crop_box)
            row["source_regions"] = regions
            if reflowed and acquired and not lines:
                row["preprocessing"] = "acquired_title_dark_strokes_max205"
        self.add_name(rows, self.crop_box, source, self.crop_frame)
        name = join_title(rows)
        key = clean_name(name, keep_long_vowel=True)
        prefix = clean_name(lines[0]["text"], keep_long_vowel=True) if 0 in lines else ""
        suffix = clean_name(lines[1]["text"], keep_long_vowel=True) if 1 in lines else ""
        if (rows and all(row["score"] >= .85 for row in rows)
                and key.startswith(prefix) and key.endswith(suffix)
                and len(key) > sum(len(clean_name(line["text"], keep_long_vowel=True)) for line in lines.values())):
            self.name_evidence = dict(text=name, source_frame=self.crop_frame,
                source_roi=self.crop_box, source=source, source_regions=regions,
                preserved_lines=list(lines.values()))

    def read_state(self, context, image, box, texts, thumbs, frame, *, first_member):
        """Read the card artwork and fill any missing numeric evidence."""
        left, top, _, _ = box
        rarity_evidence = None
        if not self.rarities:
            try:
                self.rarity, rarity_evidence = rarity_from_background(image, box)
            except ValueError as error:
                self.observations.append(dict(frame=frame, box=list(box), error=str(error)))
                return False
            self.rarities.add(self.rarity)
        rarity = self.rarity
        level, level_basis, level_raw, badge_raw = None, None, [], []
        if not self.levels:
            unacquired, badge_raw = _unacquired(image, box, texts)
            if unacquired:
                level, level_basis = 0, "unacquired_badge"
            elif rarity == "core":
                level, level_basis = 1, "core_acquired_badge_absent"
            else:
                level, level_raw = _digit(context, image, (left + 6, top + 2, 29, 26), MAX_POTENTIAL_LEVEL)
                level_basis = "left_actual_level"
        target, target_raw, target_basis = None, [], None
        thumb = [hit for hit in thumbs if inside(hit, (left + 69, top, 49, 40))]
        if not self.targets:
            if (rarity == "core" and first_member and self.index == 0
                    and selected_card(image, box)):
                target = int(detail_recommended(context, image))
                target_basis = "selected_card_detail_badge"
            elif not thumb:
                target = 0
                target_basis = "list_thumb_absent"
            elif rarity == "core":
                target = 1
                target_basis = "list_thumb"
            else:
                tx, ty, tw, _ = max(thumb, key=lambda hit: hit["score"])["box"]
                target, target_raw = _digit(context, image, (tx + tw, ty + 1, 14, 22), MAX_POTENTIAL_LEVEL)
                target_basis = "list_thumb_right_digit"
                if target == 0:
                    target = None
        if level is not None:
            self.levels.add(level)
        if target is not None:
            self.targets.add(target)
        self.observations.append(dict(frame=frame, box=list(box),
            display_condition_frame=frame,
            level=level, level_basis=level_basis, level_readings=level_raw,
            unacquired_readings=badge_raw, target_level=target, target_basis=target_basis,
            thumb_readings=thumb, target_readings=target_raw,
            rarity_class=rarity, rarity_basis="bag_card_background_color",
            rarity_color_evidence=rarity_evidence))
        return True
