"""Associate tower bag cards across pages and assemble the preset evidence."""
from collections import Counter
from dataclasses import dataclass
import re

from .bag_navigation import CONTROLS, TEXT_RULES, _knob
from .bag_preset_card import BagCard, DETAIL_TITLE_ROI, join_title
from .bag_preset_image import (
    COLUMNS, LIST_BOX, ROW_CARD_COUNTS, ROW_OFFSETS, THUMB_NODE, content_shift,
    headers, inside, matches, scrollbar_at_bottom,
)
from .image_ops import resize_cubic
from .interactor import Interactor
from .name_matching import BAG_HEADER_MIN_SCORE, clean_name
from .note_ocr import read_text
from .preset_tool import (
    bag_member_character_id, character_potentials, complete_character_catalogue,
)


OBTAINED_COUNT = re.compile(TEXT_RULES["obtained_count_pattern"])


@dataclass(frozen=True)
class _CardIssue:
    member_position: int
    slot: int
    field: str


@dataclass(frozen=True)
class DetailTarget:
    box: tuple[int, int, int, int]
    _card: BagCard

    def matches_list_name(self, key):
        return any(row["source"] == "page" and row["score"] >= .85
            and clean_name(row["text"], keep_long_vowel=True) == key
            for row in self._card.readings)


class BagPresetReader:
    def __init__(self, context, language, catalog):
        self.context = context
        self.language = language
        self._frame = 0
        self._offset = 0
        self._members = []
        self._display_conditions = {}
        self._missing = ["collection_tab:not_found"]
        self._catalog = catalog

    def _known_member(self, member):
        role = next(index for index, item in enumerate(self._members, 1) if item is member)
        observed = dict(role=role, name=member.get("name", ""), cards=[
            dict(name=card.name()[0], name_confirmed=card.name()[1], rarity_class=card.rarity)
            for card in member["cards"]])
        # Crop OCR can add a decisive character vote without advancing the frame.
        if member.get("known_observed") == observed:
            return member["known_member"]
        character = bag_member_character_id(observed, self.language, self._catalog)
        member["known_member"] = complete_character_catalogue(character_potentials(self._catalog, character, role))
        member["known_observed"] = observed
        return member["known_member"]

    def _card_missing(self, member, card):
        return card.missing(provisional=bool(clean_name(member.get("name"))) and not self._known_member(member))

    def screenshot(self):
        return self.record_frame(Interactor.capture(self.context))

    def record_frame(self, image):
        if self.context.tasker.stopping:
            raise ValueError("任务已停止")
        if image is None or not image.size:
            raise ValueError("背包潜能截图缺失")
        self.capture_size = image.shape[1], image.shape[0]
        if image.shape[:2] != (720, 1280):
            image = resize_cubic(image, (1280, 720))
        self._frame += 1
        return image

    def read_control(self, image, name):
        control = CONTROLS[name]
        try:
            knob = _knob(image, control["roi"])
        except ValueError:
            self._missing = [f"{name}:unreadable"]
            return None
        if knob["right"] != control["right"]:
            self._missing = [f"{name}:wrong_position"]
        return knob

    def pending_collection(self, *, skills_visible):
        self._missing = ["collection_tab:switch_unconfirmed" if skills_visible else "collection_list:unconfirmed"]

    def confirm_display(self, image):
        controls = {}
        for name, control in CONTROLS.items():
            knob = self.read_control(image, name)
            if knob is None or knob["right"] != control["right"]:
                return False
            controls[name] = dict(knob, roi=control["roi"])
        self._missing = ["list_position"]
        self._display_conditions[self._frame] = dict(frame=self._frame,
            basis="observed_white_knob_positions", controls=controls)
        return True

    def at_bottom(self):
        return scrollbar_at_bottom(self._visible_frame)

    def remember_view(self, image):
        self._visible_frame = image

    def view_shift(self, image):
        return content_shift(self._visible_frame, image)

    def read_page(self, current):
        # Even a late movement after Swipe advances the reference and offset together.
        shift = self.apply_scroll(current)
        if shift is None:
            return False
        if abs(shift) >= 3:
            self._missing = ["stable_visible_page"]
            return False
        if not self.confirm_display(current):
            return False
        try:
            return not self._feed(current)
        except ValueError as error:
            self._missing = [str(error)]
            return False

    def apply_scroll(self, current):
        try:
            shift = self.view_shift(current)
        except ValueError as error:
            self._missing = [str(error)]
            return None
        self._offset -= shift
        self.remember_view(current)
        return shift

    def page_complete(self):
        return not self._missing

    def unread_fields(self):
        roles = {member["position"]: role for role, member in enumerate(self._members, 1)}
        return [f"role{roles[issue.member_position]}:card{issue.slot}:{issue.field}"
                if isinstance(issue, _CardIssue) else issue for issue in self._missing]

    def party_complete(self):
        return len(self._members) == 3 and all(not self._card_missing(member, card)
            for member in self._members for card in member["cards"])

    def detail_target(self) -> DetailTarget | None:
        if not self._missing or not all(isinstance(issue, _CardIssue) and issue.field == "name"
                                        for issue in self._missing):
            return None
        targets = {_CardIssue(member["position"], index, "name"): (card, box)
            for member, card, index, box in self._visible_cards()
            if self._card_missing(member, card) == ["name"]
            and (len(self._missing) == 1 or self._known_member(member))}
        if not all(issue in targets for issue in self._missing):
            return None
        card, box = targets[self._missing[0]]
        return DetailTarget(box, card)

    def confirm_detail(self, target: DetailTarget, text, current):
        target._card.name_evidence = dict(text=text, source="selected_detail_title",
            source_frame=self._frame, source_roi=list(DETAIL_TITLE_ROI), card_box=list(target.box))
        self._missing.pop(0)
        self.remember_view(current)

    def defer_single_name(self):
        """Keep the slot's measured values until all cards of its quality are visible."""
        if len(self._missing) != 1 or not isinstance(self._missing[0], _CardIssue):
            return False
        issue = self._missing[0]
        if issue.field != "name":
            return False
        member = next(row for row in self._members if row["position"] == issue.member_position)
        card = member["cards"][issue.slot - 1]
        if not self._known_member(member) or any(
                other.name_deferred and other.rarity == card.rarity for other in member["cards"]):
            return False
        card.name_deferred = True
        self._missing.clear()
        return True

    def alternate_detail(self, target: DetailTarget, old_title):
        for _, card, _, box in self._visible_cards():
            name, confirmed = card.name()
            key = clean_name(name, keep_long_vowel=True)
            if card is not target._card and confirmed and key and key != old_title:
                return box, key
        return None

    def _feed(self, image):
        missing = []
        visible = 0
        texts = read_text(self.context, image, (295, 80, 649, 608))
        for header in headers(self.context, image):
            x, y, _, _ = header["box"]
            position = y + self._offset
            member = next((row for row in self._members if abs(row["position"] - position) < 12), None)
            if member is None:
                member = dict(position=position, name="", obtained_count=None, header_readings=[],
                              obtained_readings=[],
                              cards=[BagCard("", index) for index in range(sum(ROW_CARD_COUNTS))])
                self._members.append(member)
                self._members.sort(key=lambda row: row["position"])
            names = [row for row in texts if inside(row, (295, y - 10, 460, 35)) and row["score"] >= .65]
            if not names:
                names = read_text(self.context, image, (295, max(80, y - 10), 460, 35))
            if names:
                reading = names[0] if len(names) == 1 else dict(
                    text=join_title(names), score=min(row["score"] for row in names), fragments=names)
                member["header_readings"].append(dict(reading, frame=self._frame))
                length = len(clean_name(reading["text"]))
                score = reading["score"]
                rank = (score >= BAG_HEADER_MIN_SCORE, length, score)
                if length and rank > member.get("header_rank", ()):
                    member["name"] = reading["text"]
                    member["header_rank"] = rank
            if not member["name"]:
                missing.append(f"member@{position}:name")
            if member["obtained_count"] is not None:
                continue
            count_rows = [row for row in texts if inside(row, (x + 14, y - 10, 78, 35))]
            member["obtained_readings"].extend(dict(row, frame=self._frame) for row in count_rows)
            totals = {int(match[1]) for row in count_rows if row["score"] >= .85
                      and (match := OBTAINED_COUNT.fullmatch(row["text"]))}
            if not totals:
                count_rows = read_text(self.context, image, (x + 14, y - 10, 78, 35), only_rec=True,
                                       expected=(TEXT_RULES["obtained_count_pattern"],))
                member["obtained_readings"].extend(dict(row, frame=self._frame,
                    source="obtained_count_crop") for row in count_rows)
                totals = {int(match[1]) for row in count_rows if row["score"] >= .85
                          and (match := OBTAINED_COUNT.fullmatch(row["text"]))}
            if len(totals) == 1:
                member["obtained_count"] = totals.pop()
            else:
                missing.append(f"member@{position}:obtained_count")
        # Collect the page's raw titles before classifying its member. A weak
        # header can still be recovered by distinct core/rare card-name votes.
        for member, card, _, box in self._visible_cards():
            if card.name()[1]:
                continue
            left, top, _, _ = box
            name_box = (left + 3, top + 108, 112, 39)
            rows = [row for row in texts if inside(row, name_box) and row["score"] >= .6]
            card.add_name(rows, name_box, "page", self._frame)
            a, b, w, h = name_box
            card.crop = image[b:b + h, a:a + w].copy()
            card.crop_box, card.crop_frame = list(name_box), self._frame
        thumbs = matches(self.context, THUMB_NODE, image, LIST_BOX, .7)
        for member, card, index, box in self._visible_cards():
            if self.context.tasker.stopping:
                return ["task_stopped"]
            visible += 1
            if not self._card_missing(member, card):
                continue
            if not card.read_state(self.context, image, box, texts, thumbs, self._frame,
                                   first_member=member is self._members[0]):
                missing.append(_CardIssue(member["position"], index, "rarity"))
                continue
            if not card.name()[1] and (self._known_member(member) or not clean_name(card.name()[0])):
                card.confirm_name(self.context)
            missing.extend(_CardIssue(member["position"], index, field)
                           for field in self._card_missing(member, card))
        if not visible:
            missing.append("visible_card_layout")
        self._missing = missing
        return missing

    def _visible_cards(self):
        for member in self._members:
            origin = member["position"] - self._offset
            index = 0
            for relative, count in zip(ROW_OFFSETS, ROW_CARD_COUNTS):
                top = round(origin + relative)
                for column, card in enumerate(member["cards"][index:index + count]):
                    if 98 <= top and top + 148 <= 688:
                        yield member, card, index + column + 1, (COLUMNS[column], top, 118, 148)
                index += count

    def _finish_names(self):
        for member in self._members:
            for card in member["cards"]:
                if not self._known_member(member):
                    continue
                if self.context.tasker.stopping:
                    raise ValueError("任务已停止")
                if card.crop is None:
                    continue
                card.confirm_name(self.context)

    def result(self):
        # Later rows can identify a known character after its first titles
        # scrolled away. Revisit saved crops once before the strict name gate.
        self._finish_names()
        party = []
        for role, member in enumerate(self._members, 1):
            cards = []
            for card in member["cards"]:
                label = f"背包角色{role}卡片{card.index + 1}"
                if not card.observations:
                    raise ValueError(f"{label}未覆盖")
                for field, values in (("品质", card.rarities), ("等级", card.levels), ("推荐等级", card.targets)):
                    if len(values) != 1:
                        reason = "读数冲突" if values else "未读到"
                        raise ValueError(f"{label}{field}{reason}")
                name, confirmed = card.name()
                target = next(iter(card.targets))
                level = next(iter(card.levels))
                if not confirmed and not card.name_deferred and (self._known_member(member) or not clean_name(name)):
                    raise ValueError(f"背包角色{role}卡片{card.index + 1}完整名称未确认")
                cards.append(dict(name=name, rarity_class=card.rarity, target_level=target,
                    level=level, name_confirmed=confirmed,
                    raw=dict(name_readings=card.readings, observations=card.observations,
                             name_confirmation=card.name_evidence,
                             bag_display_index=card.index)))
                if card.name_deferred and not confirmed:
                    cards[-1]["name_deferred"] = True
            if Counter(card["rarity_class"] for card in cards) != {"core": 4, "rare": 3, "common": 9}:
                raise ValueError(f"背包角色{role}未读到完整4/3/9潜能品质")
            if not member["name"] or member["obtained_count"] is None:
                raise ValueError(f"背包角色{role}标题或获得种数未读清")
            if sum(card["level"] > 0 for card in cards) != member["obtained_count"]:
                raise ValueError(f"背包角色{role}实际持有与标题种数不一致")
            party.append(dict(role=role, name=member["name"], obtained_count=member["obtained_count"],
                cards=cards, raw=dict(header_readings=member["header_readings"],
                    obtained_count_readings=member["obtained_readings"],
                    display_conditions=[self._display_conditions[frame] for frame in sorted(
                        {row["frame"] for card in member["cards"] for row in card.observations})],
                    role_basis="game_team_list_order",
                    catalogue_order="bag_display_order", real_draw_pool_order="unknown")))
        if len(party) != 3:
            raise ValueError(f"背包只读到{len(party)}名角色")
        return party
