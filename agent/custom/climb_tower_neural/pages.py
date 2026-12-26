"""Ordered tower pages and their existing navigation responsibilities."""
from typing import NamedTuple


BAG_SKILLS_NODE = "星塔_背包_秘纹技能界面_agent"
POTENTIAL_OFFER_NODE = "星塔_节点_选择潜能_agent"


class Page(NamedTuple):
    name: str
    node: str
    modal: bool = False


# These are observations after an action, not alternate task entry routes.
PAGES = (
    Page("purchase_confirm", "星塔_节点_商店_购买协奏音符_检查确认框_agent", True),
    Page("note_detail", "星塔_神经网络_音符详情已打开", True),
    Page("note_confirm", "星塔_点击空白处关闭_agent", True),
    Page("bag", "星塔_背包_核实背包界面_agent"),
    Page("settlement", "星塔_记录界面_读取数值_agent"),
    Page("potential", "星塔_节点_进入潜能选择_agent"),
    Page("event", "星塔_节点_进入对话选择_agent"),
    Page("shop", "星塔_节点_商店_确认处于购物界面_agent"),
    Page("shop_main", "星塔_节点_商店_回到商店层_agent"),
    Page("dialogue", "星塔_节点_进入对话_agent"),
    Page("field", "星塔_神经网络_普通场景已出现"),
)
BY_NAME = {page.name: page for page in PAGES}
BAG_RETURN_PAGES = frozenset(("potential", "event", "shop", "shop_main", "dialogue", "field", "note_confirm"))
CHOICE_RESULT_PAGES = BAG_RETURN_PAGES | {"settlement"}


def _visible(context, image, page):
    result = context.run_recognition(page.node, image)
    return result and result.hit


def classify(context, image, *, candidates=None, required=None):
    """Recognize one frame, optionally ignoring frames without a required page marker.

    A missing return target rules out this frame immediately. A hit still has
    to win the usual priority order, including any modal covering the target.
    """
    if required is not None and (context.tasker.stopping or not _visible(context, image, BY_NAME[required])):
        return None
    for page in PAGES:
        if context.tasker.stopping:
            return None
        if candidates is not None and not page.modal and page.name not in candidates:
            continue
        if page.name == required or _visible(context, image, page):
            return page.name
    return None
