"""Neural-only potential observations, reusing the original layouts and reader."""
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import re
import unicodedata

from custom.climb_tower.climb_tower_potential.context import Potential, PotentialContext
from custom.climb_tower.climb_tower_potential.interactor import PotentialInteractor
from utils import logger as logger_module

from .critic.rules import MAX_POTENTIAL_LEVEL
from .interactor import Interactor
from .ocr_number import assess_amount
from .paths import data_path
from .potential_holdings import PotentialObservationIncomplete
from .potential_identity import OfferBindings
from .provisional_cards import CardBinding


logger = logger_module.get_logger(__name__)
RULES = json.loads(data_path("potential_ocr_rules.json").read_text(encoding="utf-8"))
LEVEL_ROW = re.compile(RULES["level_row_pattern"].replace("{max_level}", str(MAX_POTENTIAL_LEVEL)), re.IGNORECASE)
RECOMMEND_LEVEL_ROW = re.compile(RULES["recommend_level_row_pattern"])
LEVEL_NODE = "星塔_神经网络_潜能_识别潜能等级"
RECOMMEND_NODE = "星塔_神经网络_潜能_识别推荐等级"
NAME_NODE = "星塔_神经网络_潜能_识别潜能名称"
POTENTIAL_NODE = "星塔_神经网络_潜能_"


@dataclass(slots=True)
class NeuralPotentialContext(PotentialContext):
    offer_bindings: OfferBindings = OfferBindings()
    reward_source: str | None = None

    @property
    def bindings(self) -> tuple[CardBinding, ...]:
        return self.offer_bindings.cards

    @property
    def resolved_items(self):
        """Catalogue rows and provenance consumed by the tracker."""
        return tuple(binding.item for binding in self.bindings)

    def __post_init__(self):
        layouts = deepcopy(self.params.potential_layouts)
        top, height = RULES["level_band"]
        for _, rows in layouts.items():
            for row in rows:
                x, _, width, _ = row.general_potential_level_roi
                row.general_potential_level_roi = [x, top, width, height]
        self.params = replace(self.params, potential_layouts=layouts)

    @property
    def refreshable(self):
        """The model decides within the wallet, without the ordinary tower's refresh budget."""
        return 0 <= self.refresh_cost <= self.current_coin


def potential_levels_valid(old, new, source):
    """Whether one card's level change can appear on a page of this source."""
    if old == 0:
        return source != "enhance" and 1 <= new <= 3
    if source == "enhance":
        return 1 <= old < MAX_POTENTIAL_LEVEL and new in (old + 1, min(MAX_POTENTIAL_LEVEL, old + 2))
    return 1 <= old < MAX_POTENTIAL_LEVEL and new == old + 1


def read_offer_header(interactor, data):
    data.current_coin = interactor.get_current_coin()
    data.core_potential = interactor.check_core_potential()
    needs_price = not data.core_potential and data.params.potential_source != "enhance"
    data.refresh_cost = interactor.get_refresh_cost() if needs_price else -1
    data.potential_rarities = interactor.get_potentials_rarity(data.core_potential)
    if data.params.potential_source != "enhance":
        data.team_level = interactor.get_team_level()
    missing = []
    if not 1 <= data.potential_count <= 3:
        missing.append("品质定位")
    if data.current_coin < 0:
        logger.debug("潜能页钱包未确认 %s", interactor.wallet_regions)
        missing.append("钱包")
    if needs_price and data.refresh_cost < 0:
        missing.append("刷新费用")
    if missing:
        raise PotentialObservationIncomplete(
            f"潜能页未确认：{'、'.join(missing)}（品质框 {data.potential_count}，"
            f"钱包 {data.current_coin}，刷新费 {data.refresh_cost}）")


def card_signature(item, rarity, old_level, new_level):
    return item["identity"], item["role"], rarity, old_level, new_level


def selected_potential_index(buttons, bounds):
    """Map the left edge of the Take button to its slot, or -1 if unlocated."""
    if not buttons:
        return -1
    x = buttons[0][0]
    return next((i for i, (low, high) in enumerate(bounds) if low <= x <= high), -1)


def rarity_anchors_by_slot(layouts, anchors):
    """Locate rarity templates by their centers, even if a slot was missed."""
    slots = {}
    for rarity, box in anchors:
        center_x = box[0] + box[2] / 2
        slot = next((i for i, layout in enumerate(layouts)
                     if layout.general_potential_roi[0] <= center_x
                     < layout.general_potential_roi[0] + layout.general_potential_roi[2]), None)
        if slot is None or slot in slots:
            return None
        slots[slot] = rarity, box
    return slots


def name_roi(card: Potential, selected_offset=0):
    roi = card.core_potential_name_roi if card.core else card.general_potential_name_roi
    return card._get_adjusted_roi(roi, selected_offset)


def level_roi(card: Potential, selected_offset):
    return card._get_adjusted_roi(card.general_potential_level_roi, selected_offset)


def read_recommendations(screen, potentials):
    boxes = screen.get_recommended_potential()
    for card in potentials:
        card.recommended, card.recommended_level = False, 0
    for box in boxes:
        card = next((p for p in potentials if p.x_bound[0] <= box[0] <= p.x_bound[1]), None)
        if card is None:
            raise PotentialObservationIncomplete("推荐图标未对应实际潜能卡片")
        card.recommended = True
        card.recommended_level = 1 if card.core else screen.get_recommend_level(box)


class NeuralPotentialInteractor(Interactor, PotentialInteractor):
    def get_refresh_cost(self):
        return self.read_number("星塔_神经网络_识别刷新花费")

    def get_team_level(self):
        node = POTENTIAL_NODE + "识别队伍升级"
        rows = self._recognize(node)
        if self._valid_ocr(node, rows) and rows:
            level = re.search(r"\d+", rows[0].text)
            if level:
                return int(level.group())
        return -1

    def get_potential_name(self, roi):
        return " ".join(row.text for row in self._recognize(NAME_NODE, roi=roi))

    def get_potential_level(self, roi):
        marker_roi = [*roi[:3], roi[3] + RULES["level_marker_bottom_padding"]]
        marker = self._recognize("星塔_神经网络_潜能_定位等级上升图标", roi=marker_roi)
        if marker and (width := marker[0].box[0] - roi[0]) > 0:
            marker_roi[2] = width
            roi = [roi[0], roi[1], width, roi[3]]
        transition = self._recognize("星塔_神经网络_潜能_定位等级过渡图标", roi=marker_roi)
        if len(transition) == 1:
            box = transition[0].box
            right = box[0] + box[2]
            before = self._recognize(LEVEL_NODE, roi=[roi[0], roi[1], box[0] - roi[0], roi[3]])
            after = self._recognize(LEVEL_NODE, roi=[right, roi[1], roi[0] + roi[2] - right, roi[3]])
            return self._parse_level_text([" ".join(row.text for row in before), "▶",
                                           " ".join(row.text for row in after)])
        return self._parse_level_text([row.text for row in self._recognize(LEVEL_NODE, roi=roi)])

    @staticmethod
    def _parse_level_text(texts):
        match = LEVEL_ROW.fullmatch(unicodedata.normalize("NFKC", " ".join(texts)))
        if match:
            first, second = match.groups()
            if second is None:
                return 0, int(first)
            if int(first) < int(second):
                return int(first), int(second)
        logger.debug("Potential base levels remain unconfirmed: %s", texts)
        return -1, -1

    def get_recommend_level(self, roi):
        result = self.context.run_recognition(RECOMMEND_NODE, self.image,
            {RECOMMEND_NODE: {"recognition": {"param": {"roi": list(roi)}}}})
        def amount(row):
            match = RECOMMEND_LEVEL_ROW.fullmatch(unicodedata.normalize("NFKC", row.text))
            return match[1] if match else row.text

        value, _, _ = assess_amount(
            (amount(row) for row in result.filtered_results) if result and result.hit else (),
            ((amount(row), row.score) for row in result.all_results) if result else ())
        return value if value is not None and 1 <= value <= MAX_POTENTIAL_LEVEL else -1

    def get_rarity_anchors(self):
        anchors = [(kind, hit.box) for kind, node in (
            ("common", "星塔_节点_选择潜能_识别普通潜能数量_agent"),
            ("rare", "星塔_节点_选择潜能_识别稀有潜能数量_agent")) for hit in self._recognize(node)]
        return sorted(anchors, key=lambda anchor: anchor[1][0])

    def get_potentials_rarity(self, core_potential=False):
        if core_potential:
            return ["core"] * 3 if self.check_core_potential() else []
        anchors = self.get_rarity_anchors()
        return [kind for kind, _ in anchors]

    def get_selected_potential_index(self, bounds):
        return selected_potential_index(self.get_select_button(), bounds)
