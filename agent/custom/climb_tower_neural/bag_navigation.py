"""Bag controls and navigation shared by initial setup and note rereads."""
import json
from .paths import data_path
from .image_ops import bgr_to_hsv, connected_components, in_range
from .note_ocr import OCR_RULES, TEXT_NODE

SKILLS_READY = "星塔_背包_秘纹技能界面_agent"
TEXT_RULES = json.loads(data_path("bag_preset_rules.json").read_text(encoding="utf-8"))
CONTROLS = TEXT_RULES["controls"]


def _knob(image, box):
    x, y, width, height = box
    hsv = bgr_to_hsv(image[y:y + height, x:x + width])
    mask = in_range(hsv, (0, 0, 210), (179, 75, 255))
    _, components = connected_components(mask)
    candidates = [blob for blob in components if blob.area >= height * height * .13
                  and blob.height >= height * .55]
    if not candidates:
        raise ValueError("背包潜能筛选开关未读清")
    knob = max(candidates, key=lambda blob: blob.area)
    return dict(right=knob.center_x > width / 2, center=(x + knob.center_x, y + knob.center_y),
                box=[x + knob.left, y + knob.top, knob.width, knob.height])


def _collection_tab(context, image, language):
    detail = context.run_recognition(TEXT_NODE, image, {
        TEXT_NODE: {"recognition": {"type": "OCR", "param": {
            "roi": [5, 95, 255, 90], "only_rec": False,
            "threshold": OCR_RULES["ocr"]["threshold"], "replace": [],
            "expected": TEXT_RULES["collection_tab_patterns"][language]}}}})
    rows = detail.filtered_results if detail and detail.hit else []
    if rows:
        x, y, width, height = max(rows, key=lambda row: row.score).box
        return x + width / 2, y + height / 2
    return None


def _click_target(center, size):
    x, y = center
    width, height = size
    return [round(x * width / 1280), round(y * height / 720), 1, 1]
