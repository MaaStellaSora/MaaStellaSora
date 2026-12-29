"""Tower pages recognized after an action, and the markers that identify them."""

BAG_SKILLS_NODE = "星塔_背包_秘纹技能界面_agent"
POTENTIAL_OFFER_NODE = "星塔_节点_选择潜能_agent"
SETTLEMENT_NODE = "星塔_记录界面_读取数值_agent"

# An overlay blurs the page behind it, so two markers never share a frame and the order only puts cheap
# templates before OCR. One exception: an offer is already visible while the field behind it is still
# sharp, so potential comes before field.
PAGES = {
    "event": "星塔_节点_进入对话选择_agent",
    "potential": "星塔_节点_进入潜能选择_agent",
    "field": "星塔_神经网络_普通场景已出现",
    "dialogue": "星塔_节点_进入对话_agent",
    "shop": "星塔_节点_商店_确认处于购物界面_agent",
    "note_confirm": "星塔_点击空白处关闭_agent",
    "shop_main": "星塔_节点_商店_回到商店层_agent",
    "bag": "星塔_背包_核实背包界面_agent",
}
TOWER_PAGES = frozenset(PAGES) - {"bag"}


def on_page(context, image, page):
    result = context.run_recognition(PAGES[page], image)
    return bool(result and result.hit)


def classify(context, image, candidates):
    """Name the page on this frame. Pass only the pages that can be there."""
    return next((page for page in PAGES if page in candidates and on_page(context, image, page)), None)
