"""活动页任务的活动列表扫描。"""

from dataclasses import dataclass
from time import sleep

import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_recognition import CustomRecognition

from .interactor_template import Interactor
from utils import logger as logger_module


logger = logger_module.get_logger(__name__)

EVENT_NODE_TO_START_NODE = {
    "__其他活动_识别角色试用": "其他活动_角色试用开始",
}
SELECTED_EVENT_NODE = "__其他活动_识别已选活动"
BOTTOM_BANNER_NODE = "__其他活动_识别底部banner是否重复"
SWIPE_NODE = "__其他活动_向下滑动banner"
LAST_BANNER_IMAGE = "last_banner"
BOTTOM_BANNER_MARGIN = 5
MAX_SWIPES = 10


@dataclass(frozen=True, slots=True)
class _EventTarget:
    node: str
    start_node: str
    roi: tuple[int, int, int, int]


@dataclass(slots=True)
class _ScanSession:
    context: Context
    interactor: Interactor
    bottom_banner_roi: tuple[int, int, int, int]
    events: list[_EventTarget]
    has_scanned_once: bool = False
    swipe_count: int = 0

    def _crop_bottom_banner(self) -> np.ndarray:
        x, y, w, h = self.bottom_banner_roi
        m = BOTTOM_BANNER_MARGIN
        return self.interactor.image[y + m : y + h - m, x + m : x + w - m]

    def _save_bottom_banner(self) -> bool:
        self.interactor.screenshot()
        bottom_banner = self._crop_bottom_banner().copy()
        if not self.context.override_image(LAST_BANNER_IMAGE, bottom_banner):
            logger.error("$agent.custom.other_events._save_bottom_banner.failed")
            return False
        return True

    def _get_selected_event_position(self) -> tuple[int, int] | None:
        if not self.has_scanned_once:
            return None
        selected = self.interactor._recognize(SELECTED_EVENT_NODE)
        if not selected:
            return None
        _, y, _, h = selected[0].box
        return y, y + h

    def _find_top_event(self, selected_bottom: int | None) -> tuple[str, list[int]] | None:
        candidates = (
            (match.box[1], event.start_node, list(match.box))
            for event in self.events
            if (roi := _clip_roi_top(event.roi, selected_bottom)) is not None
            for match in self.interactor._recognize(event.node, roi=roi)
        )
        best = min(candidates, key=lambda item: item[0], default=None)
        return (best[1], best[2]) if best is not None else None

    def _check_bottom_banner(self) -> bool:
        repeated = bool(
            self.interactor._recognize(
                BOTTOM_BANNER_NODE,
                template=LAST_BANNER_IMAGE,
            )
        )
        if repeated:
            logger.debug("$agent.custom.other_events._check_bottom_banner.repeated")
        return repeated

    def _run_event(self, start_node: str, event_box: list[int]) -> bool:
        if not self.interactor.click(event_box):
            logger.error("$agent.custom.other_events._run_event.click_failed")
            return False
        sleep(1)

        task = self.context.run_task(start_node)
        if task is None or not task.status.succeeded:
            logger.error(
                "$agent.custom.other_events._run_event.failed",
                {"node": start_node},
            )
            return False

        logger.debug(
            "$agent.custom.other_events._run_event.completed",
            {"node": start_node},
        )
        self.interactor.screenshot()
        self.has_scanned_once = True
        return True

    def _swipe_and_check_bottom(self) -> bool | None:
        if self.swipe_count >= MAX_SWIPES:
            logger.error(
                "$agent.custom.other_events._swipe_and_check_bottom.limit_reached",
                {"max_swipes": MAX_SWIPES},
            )
            return None
        if not self._save_bottom_banner():
            return None
        if not self.interactor.run(SWIPE_NODE, {}):
            logger.error("$agent.custom.other_events._swipe_and_check_bottom.swipe_failed")
            return None
        self.swipe_count += 1

        self.interactor.screenshot()
        bottom_repeated = self._check_bottom_banner()
        if bottom_repeated is False:
            self.has_scanned_once = True
        return bottom_repeated

    def run(self) -> bool:
        bottom_y = self.bottom_banner_roi[1]

        while not self.context.tasker.stopping:
            position = self._get_selected_event_position()
            skip_scan = position is not None and position[0] > bottom_y
            selected_bottom = position[1] if position is not None else None

            if not skip_scan and (top_event := self._find_top_event(selected_bottom)):
                if not self._run_event(*top_event):
                    return False
                continue

            if self.context.tasker.stopping:
                return False

            bottom_repeated = self._swipe_and_check_bottom()
            if bottom_repeated is None:
                return False
            if bottom_repeated:
                return True

        return False


def _clip_roi_top(
    roi: tuple[int, int, int, int],
    min_y: int | None,
) -> list[int] | None:
    x, y, w, h = roi
    top = y if min_y is None else max(y, min_y)
    height = y + h - top
    return [x, top, w, height] if height > 0 else None


def _get_node_roi(context: Context, node_name: str) -> tuple[int, int, int, int] | None:
    data = context.get_node_data(node_name)
    if data is None:
        logger.error(
            "$agent.custom.other_events.node_missing",
            {"node": node_name},
        )
        return None
    x, y, w, h = data["recognition"]["param"]["roi"]
    return (x, y, w, h)


def _load_enabled_events(context: Context) -> list[_EventTarget] | None:
    events: list[_EventTarget] = []
    for event_node, start_node in EVENT_NODE_TO_START_NODE.items():
        data = context.get_node_data(event_node)
        if data is None:
            logger.error(
                "$agent.custom.other_events.node_missing",
                {"node": event_node},
            )
            return None
        if data["enabled"]:
            x, y, w, h = data["recognition"]["param"]["roi"]
            events.append(_EventTarget(event_node, start_node, (x, y, w, h)))
    return events


@AgentServer.custom_recognition("select_event")
class SelectEventRecognition(CustomRecognition):
    """依次扫描活动 banner，命中后点击并运行对应活动入口。"""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult | None:
        empty_result = CustomRecognition.AnalyzeResult(
            box=argv.roi,
            detail={"活动入口": None},
        )

        bottom_banner_roi = _get_node_roi(context, BOTTOM_BANNER_NODE)
        if bottom_banner_roi is None:
            return None

        events = _load_enabled_events(context)
        if events is None:
            return None
        if not events:
            logger.info("$agent.custom.other_events.analyze.no_enabled_events")
            return empty_result

        interactor = Interactor(context)
        interactor.image = argv.image
        session = _ScanSession(
            context=context,
            interactor=interactor,
            bottom_banner_roi=bottom_banner_roi,
            events=events,
        )
        if not session.run():
            return None

        logger.info("$agent.custom.other_events.analyze.completed")
        return empty_result
