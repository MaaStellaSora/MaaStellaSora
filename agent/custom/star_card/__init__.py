"""命运星牌局专用插件（纯规则决策引擎）。"""

try:
    from .star_card_actions import (
        StarCardConfirmPick,
        StarCardConfirmSkipPick,
        StarCardHandleWinPrompt,
        StarCardRoundDecide,
        StarCardSelectContract,
        StarCardSelectStage,
    )

    __all__ = [
        "StarCardSelectStage",
        "StarCardRoundDecide",
        "StarCardSelectContract",
        "StarCardConfirmPick",
        "StarCardConfirmSkipPick",
        "StarCardHandleWinPrompt",
    ]
except ModuleNotFoundError as exc:
    # 离线纯 Python 环境（无 MaaFramework 依赖）仍可安全导入 strategy_engine
    if exc.name and exc.name.split(".")[0] not in {"maa", "utils"}:
        raise
    __all__ = []
