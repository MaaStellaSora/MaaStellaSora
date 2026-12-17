from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_recognition import CustomRecognition

from .interactor_template import Interactor

from utils import logger as logger_module

logger = logger_module.get_logger(__name__)

STAGE_RECOGNITION_NODE = "__活动自动推图_识别关卡编号"


def _stage_key(text: str) -> list[int]:
    difficulty, stage = text.split("-", 1)
    return [int(difficulty), int(stage)]


@AgentServer.custom_recognition("event_stage_auto_pushing_stage_selection")
class EventStageAutoPushingStageSelection(CustomRecognition):
    """记录本次选中的关卡，并选择编号更大的最低关卡。"""

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:
        interactor = Interactor(context)
        interactor.image = argv.image
        stage_results = interactor._recognize(STAGE_RECOGNITION_NODE)
        if not stage_results:
            logger.warning("$agent.custom.reco.event_stage_auto_pushing.no_stage_results")
            return CustomRecognition.AnalyzeResult(box=None, detail={})

        candidates = [(_stage_key(result.text), result.text, result.box) for result in stage_results]

        candidates.sort(key=lambda item: item[0])
        node_data = context.get_node_data(argv.node_name)
        attach = node_data["attach"]

        minimum = attach.get("minimum_stage") or []
        if minimum:
            selected = next(
                (candidate for candidate in candidates if candidate[0] > minimum),
                None,
            )
            if selected is None:
                logger.info(
                    "$agent.custom.reco.event_stage_auto_pushing.no_matching_stage",
                    {"value_1": "-".join(str(value) for value in minimum)},
                )
                return CustomRecognition.AnalyzeResult(box=None, detail={})
        else:
            selected = candidates[0]

        selected_key, selected_text, selected_box = selected
        context.override_pipeline(
            {
                argv.node_name: {
                    "attach": {
                        "minimum_stage": selected_key,
                    }
                }
            }
        )

        logger.info(
            "$agent.custom.reco.event_stage_auto_pushing.stage_selected",
            {"value_1": selected_text},
        )
        return CustomRecognition.AnalyzeResult(box=selected_box, detail={"stage": selected_text})
