"""其他活动任务的活动列表扫描。"""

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
MAX_SWIPES = 10


def _crop_bottom_banner(image: np.ndarray, roi: list[int]) -> np.ndarray:
    x, y, width, height = roi
    margin = 5
    return image[y + margin:y + height - margin, x + margin:x + width - margin]


@AgentServer.custom_recognition("select_event")
class SelectEventRecognition(CustomRecognition):
    """依次扫描活动 banner，命中后点击并运行对应活动入口。"""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult | None:
        bottom_banner_data = context.get_node_data(BOTTOM_BANNER_NODE)
        if bottom_banner_data is None:
            logger.error(f"活动 banner 节点不存在：{BOTTOM_BANNER_NODE}")
            return None
        bottom_banner_roi = bottom_banner_data["recognition"]["param"]["roi"]

        enabled_event_nodes = {}
        for event_node, start_node in EVENT_NODE_TO_START_NODE.items():
            event_data = context.get_node_data(event_node)
            if event_data is None:
                logger.error(f"活动 banner 节点不存在：{event_node}")
                return None
            if event_data["enabled"]:
                enabled_event_nodes[event_node] = (start_node, event_data)

        if not enabled_event_nodes:
            logger.info("没有启用的活动入口")
            return CustomRecognition.AnalyzeResult(
                box=argv.roi,
                detail={"活动入口": None},
            )

        interactor = Interactor(context)
        interactor.image = argv.image
        has_scanned_once = False
        has_last_banner = False
        swipe_count = 0

        while not context.tasker.stopping:
            selected_bottom = None
            skip_event_scan = False
            if has_scanned_once:
                selected = interactor._recognize(SELECTED_EVENT_NODE)
                if selected:
                    _, selected_y, _, selected_height = selected[0].box
                    if selected_y > bottom_banner_roi[1]:
                        skip_event_scan = True
                    else:
                        selected_bottom = selected_y + selected_height

            event_completed = False
            if not skip_event_scan:
                for event_node, (start_node, event_data) in enabled_event_nodes.items():
                    event_roi = event_data["recognition"]["param"]["roi"].copy()
                    if selected_bottom is not None and selected_bottom > event_roi[1]:
                        roi_bottom = event_roi[1] + event_roi[3]
                        event_roi[1] = selected_bottom
                        event_roi[3] = roi_bottom - selected_bottom

                    if event_roi[3] <= 0:
                        continue

                    matches = interactor._recognize(event_node, roi=event_roi)
                    if not matches:
                        continue

                    if context.tasker.stopping:
                        return None
                    if not interactor.click(list(matches[0].box)):
                        logger.error("点击活动 banner 失败")
                        return None
                    sleep(1)
                    if context.tasker.stopping:
                        return None

                    task = context.run_task(start_node)
                    if task is None or not task.status.succeeded:
                        logger.error(f"活动流程执行失败：{start_node}")
                        return None

                    logger.info(f"活动流程完成：{start_node}")
                    interactor.screenshot()
                    has_scanned_once = True
                    event_completed = True
                    break

            if event_completed:
                continue

            if context.tasker.stopping:
                return None
            if swipe_count >= MAX_SWIPES:
                logger.error(f"活动列表下滑超过最大次数：{MAX_SWIPES}")
                return None
            if not interactor.run(SWIPE_NODE, {}):
                logger.error("活动列表向下滑动失败")
                return None
            swipe_count += 1

            interactor.screenshot()
            bottom_banner = _crop_bottom_banner(interactor.image, bottom_banner_roi)
            if has_last_banner and interactor._recognize(
                BOTTOM_BANNER_NODE,
                roi=bottom_banner_roi,
                template=LAST_BANNER_IMAGE,
            ):
                logger.info("活动列表底部 banner 已重复，停止扫描")
                break

            if not context.override_image(LAST_BANNER_IMAGE, bottom_banner.copy()):
                logger.error("保存活动列表底部 banner 失败")
                return None
            has_scanned_once = True
            has_last_banner = True

        if context.tasker.stopping:
            return None

        logger.info("活动列表中没有已登记的活动 banner")
        return CustomRecognition.AnalyzeResult(
            box=argv.roi,
            detail={"活动入口": None},
        )
