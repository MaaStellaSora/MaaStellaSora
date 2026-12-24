"""Neural-only evidence and fixed-menu adapters over Maa's event reader."""
from dataclasses import dataclass, field
import re
from types import SimpleNamespace

from maa.define import BoxAndScoreResult, OCRResult

from custom.climb_tower.climb_tower_event.main import (
    EventRecognition as OfficialEventRecognition,
)
from custom.climb_tower.climb_tower_event.models import Choice as OfficialChoice

LOCATION_NODE = "星塔_节点_对话选择_定位选项位置_agent"
CHOICE_NODE = "星塔_节点_对话选择_识别选项文本_agent"
CONSEQUENCE_NODE = "星塔_节点_对话选择_识别选项后果_agent"
QUESTION_NODE = "星塔_节点_对话选择_识别问题文本_agent"
EVENT_MENU_NODE = "星塔_节点_进行对话选择_agent"


@dataclass(slots=True)
class Choice(OfficialChoice):
    observations: dict = field(default_factory=dict)


def _observation(result, node, box, replacements):
    rows = [item for item in getattr(result, "filtered_results", ()) if isinstance(item, OCRResult)]
    raw = [item for item in getattr(result, "all_results", ()) if isinstance(item, OCRResult)] or rows
    cleared_boxes = set()
    for original in raw:
        if not original.text.strip():
            continue
        replaced = original.text
        for pattern, replacement in replacements:
            replaced = re.sub(pattern, replacement, replaced)
        if not replaced.strip():
            cleared_boxes.add(tuple(original.box))
    rows = [item for item in rows if item.text.strip() or tuple(item.box) not in cleared_boxes]
    return dict(node_name=node, roi_anchor=box,
                complete=bool(result and result.hit and rows and all(item.text.strip() for item in rows)),
                raw=[dict(text=item.text, box=list(item.box), score=item.score) for item in raw])


def _centered_rows(anchors, center, stride):
    rows = sorted(anchor.box[1] + anchor.box[3] / 2 for anchor in anchors)
    top = center - stride * (len(rows) - 1) / 2
    # Different menu sizes can be half a row apart. A known truncated layout
    # must not be sent to the matcher as an apparently shorter visible menu.
    return all(abs(y - (top + index * stride)) < stride / 4 for index, y in enumerate(rows))


class _ReadingContext:
    """Collect the original reader's OCR calls without reading a menu twice."""
    def __init__(self, context):
        self.context = context
        self.observations = {}
        params = (context.get_node_data(CHOICE_NODE) or {}).get("recognition", {}).get("param", {})
        self.title_replacements = params.get("replace", [])
        self.question = context.get_node_data(QUESTION_NODE)["recognition"]["param"]
        self.question_offset = self.question["roi_offset"]
        self.layout = (context.get_node_data(LOCATION_NODE) or {}).get("attach", {})

    def __getattr__(self, name):
        return getattr(self.context, name)

    def run_recognition(self, node, image, *args, **kwargs):
        if node == QUESTION_NODE:
            kwargs["pipeline_override"] = {node: {"recognition": {"param": {"roi_offset": self.question_offset}}}}
        result = self.context.run_recognition(node, image, *args, **kwargs)
        if node == self.question["roi"] and result and result.hit:
            x, _, width, _ = result.best_result.box
            dx, dy, dw, dh = self.question["roi_offset"]
            self.question_offset = [dx, dy, min(dw, image.shape[1] - x - width - dx), dh]
        if node == LOCATION_NODE and result and result.hit:
            anchors = [item for item in result.filtered_results if isinstance(item, BoxAndScoreResult)]
            complete = not self.layout or _centered_rows(anchors, self.layout["row_center_y"], self.layout["row_stride"])
            return SimpleNamespace(hit=bool(anchors) and complete, filtered_results=anchors)
        if node == QUESTION_NODE:
            self.observations[node] = _observation(result, node, None, [])
        if node in (CHOICE_NODE, CONSEQUENCE_NODE):
            box = kwargs["pipeline_override"][node]["recognition"]["param"]["roi"]
            replacements = self.title_replacements if node == CHOICE_NODE else []
            self.observations[node, tuple(box)] = _observation(result, node, box, replacements)
        return result


def read_menu_text(context, image, lang_type):
    observed = _ReadingContext(context)
    question = OfficialEventRecognition._get_question_text(observed, image, lang_type)
    if not observed.observations.get(QUESTION_NODE, {}).get("complete"):
        question = ""
    choices = [Choice(text=choice.text, consequence=choice.consequence, box=choice.box,
                      observations=dict(text=observed.observations[CHOICE_NODE, tuple(choice.box)],
                                        consequence=observed.observations[CONSEQUENCE_NODE, tuple(choice.box)]))
               for choice in OfficialEventRecognition._get_choice_texts(observed, image, lang_type)]
    return question, choices
