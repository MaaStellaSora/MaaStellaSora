"""Bind collection evidence to the bag scan's Pipeline nodes."""
import numpy as np

from . import ui_flow
from .bag_cursor import park_bag_cursor
from .bag_preset_card import read_detail_title
from .bag_preset_image import LIST_BOX, collection_visible, scrollbar_rows, selected_card
from .bag_preset_reader import BagPresetReader
from .name_matching import clean_name
from .pages import BAG_SKILLS_NODE
from .ui_flow import HIT, with_frame_context


PREFIX = "星塔_神经网络_背包预设_"
COLLECTION_TAB_NODE = PREFIX + "潜能收集标签"
SCROLL_NODE = "星塔_神经网络_背包潜能_向下"
SCROLL_TOP_NODE = "星塔_神经网络_背包潜能_置顶"


def _collection_tab(context, image):
    detail = context.run_recognition(COLLECTION_TAB_NODE, image)
    rows = detail.filtered_results if detail and detail.hit else []
    if not rows:
        return None
    x, y, width, height = max(rows, key=lambda row: row.score).box
    return x + width / 2, y + height / 2


def _click_target(center, size):
    x, y = center
    width, height = size
    return [round(x * width / 1280), round(y * height / 720), 1, 1]


class _DisplayEvidence:
    """Keep the most recent tab or toggle target for the next verification."""

    def __init__(self, reader):
        self.reader = reader
        self.switching = None

    def ready(self, context, raw):
        image = self.reader.record_frame(raw)
        return HIT if collection_visible(context, image) and self.reader.confirm_display(image) else None

    def switch_target(self, context, raw):
        image = self.reader.record_frame(raw)
        if not collection_visible(context, image):
            self.switching = "collection_tab"
            center = _collection_tab(context, image)
        else:
            self.switching = "all_cards"
            center = self._filtering_knob(image)
        return _click_target(center, self.reader.capture_size) if center else None

    def _filtering_knob(self, image):
        knob = self.reader.read_all_cards(image)
        return knob.center if knob and knob.right else None

    def switched(self, context, raw):
        image = self.reader.record_frame(raw)
        if self.switching == "collection_tab":
            if collection_visible(context, image):
                return HIT
            skills = context.run_recognition(BAG_SKILLS_NODE, image)
            self.reader.pending_collection(skills_visible=bool(skills and skills.hit))
            return None
        knob = self.reader.read_all_cards(image)
        return HIT if knob and not knob.right else None

    def original(self, context, raw):
        image = self.reader.record_frame(raw)
        if self.switching == "collection_tab":
            skills = context.run_recognition(BAG_SKILLS_NODE, image)
            center = _collection_tab(context, image) if skills and skills.hit else None
        else:
            center = self._filtering_knob(image)
        return _click_target(center, self.reader.capture_size) if center else None


class _ScrollEvidence:
    """Measure scrolling and remember the evidence used to stop scanning."""

    def __init__(self, reader):
        self.reader = reader
        self.before_top = None
        reader.remember_view(reader.screenshot())

    def at_top(self, _, raw):
        image = self.reader.record_frame(raw)
        rows = scrollbar_rows(image)
        x, y, width, height = LIST_BOX
        viewport = np.s_[y:y + height, x:x + width]
        unchanged = self.before_top is not None and not len(rows) and np.mean(np.abs(
            image[viewport].astype(np.int16) - self.before_top[viewport].astype(np.int16))) < 1
        if (len(rows) and rows[0] < 12) or unchanged:
            self.reader.remember_view(image)
            return HIT
        return None

    def top_swipe(self, _, raw):
        self.before_top = self.reader.record_frame(raw)
        return HIT

    def swipe(self, _, raw):
        self.reader.remember_view(self.reader.record_frame(raw))
        return HIT

    def shifted(self, _, raw):
        shift = self.reader.apply_scroll(self.reader.record_frame(raw))
        return HIT if shift is not None else None


class _DetailEvidence:
    """Verify a selected card's title and the alternate-card fallback."""

    def __init__(self, reader):
        self.reader = reader
        self.target = None
        self.alternate = None
        self.old_title = ""
        self.previous_title = None
        self.failure = None

    def _title(self, image):
        return read_detail_title(self.reader.context, image)

    def _selected_title(self, image, box):
        if not selected_card(image, box):
            self.failure = "target_not_selected"
            return None
        try:
            if abs(self.reader.view_shift(image)) >= 3:
                self.failure = "list_moved"
                return None
        except ValueError:
            self.failure = "list_overlap_unconfirmed"
            return None
        self.failure = "empty_title"
        return self._title(image)

    def _click_card(self, box):
        x, y, width, height = box
        return _click_target((x + width / 2, y + height / 2), self.reader.capture_size)

    def _observe_title(self, key):
        matched = key is not None and key == self.previous_title
        self.previous_title = key
        return matched

    def detail_target(self, raw):
        image = self.reader.record_frame(raw)
        target = self.reader.detail_target()
        if target is None:
            self.failure = "no_detail_target"
            return None
        self.target = target
        self.old_title = clean_name(self._title(image), keep_long_vowel=True)
        self.alternate = None
        self._observe_title(None)
        if not self.old_title and not selected_card(image, target.box):
            self.failure = "previous_title_unreadable"
            return None
        return self._click_card(target.box)

    def detail_title(self, raw):
        image = self.reader.record_frame(raw)
        text = self._selected_title(image, self.target.box)
        key = clean_name(text, keep_long_vowel=True)
        valid = key and (key != self.old_title or self.target.matches_list_name(key))
        if not self._observe_title(key if valid else None):
            if key:
                self.failure = "unstable_title" if valid else "unchanged_title"
            return None
        self.failure = None
        self.reader.confirm_detail(self.target, text, image)
        return HIT

    def alternate_target(self, _, raw):
        self.reader.record_frame(raw)
        candidate = self.reader.alternate_detail(self.target, self.old_title)
        if candidate is None:
            self.failure = "no_alternate_card"
            return None
        self.alternate = candidate
        self._observe_title(None)
        return self._click_card(candidate[0])

    def alternate_title(self, raw):
        image = self.reader.record_frame(raw)
        text = self._selected_title(image, self.alternate[0])
        key = clean_name(text, keep_long_vowel=True)
        valid = key and key == self.alternate[1]
        if not self._observe_title(key if valid else None):
            if key:
                self.failure = "unstable_title" if valid else "title_mismatch"
            self.failure = "alternate_" + self.failure
            return None
        self.old_title = key
        self._observe_title(None)
        return self._click_card(self.target.box)


def _swipe_overrides(context, size):
    if size == (1280, 720):
        return {}
    overrides = {}
    for node in (SCROLL_TOP_NODE, SCROLL_NODE):
        params = context.get_node_data(node)["action"]["param"]
        overrides[node] = {"action": {"param": {
            "begin": _click_target(params["begin"][:2], size),
            "end": [_click_target(point[:2], size) for point in params["end"]],
        }}}
    return overrides


def read_preset_pages(reader):
    """Bind evidence for one collection scan to the resource graph."""
    context = reader.context
    display = _DisplayEvidence(reader)
    scroll = _ScrollEvidence(reader)
    details = _DetailEvidence(reader)

    def read_page(raw):
        return HIT if reader.read_page(reader.record_frame(raw)) else None

    observers = {PREFIX + name: callback for name, callback in {
        "显示就绪": display.ready, "切换": display.switch_target, "切换完成": display.switched,
        "切换补点": display.original, "已置顶": scroll.at_top,
        "页面完整": lambda *_: HIT if reader.page_complete() else None,
        "暂存缺名卡": lambda *_: HIT if reader.defer_single_name() else None,
        "扫描完成": lambda *_: HIT if reader.party_complete() else None,
        "已到底": lambda *_: HIT if reader.at_bottom() else None,
        "滚动完成": scroll.shifted,
        "另选卡片": details.alternate_target,
    }.items()}
    observers.update({PREFIX + name: with_frame_context(reader, callback) for name, callback in {
        "读取页面": read_page, "详情目标": details.detail_target, "详情名称": details.detail_title,
        "返回目标卡": details.alternate_title,
    }.items()})
    observers.update({SCROLL_TOP_NODE: scroll.top_swipe, SCROLL_NODE: scroll.swipe})
    for node in (SCROLL_TOP_NODE, SCROLL_NODE):
        context.clear_hit_count(node)
    result = ui_flow.run_observed_task(context, PREFIX + "准备显示", observers,
                                       overrides=_swipe_overrides(context, reader.capture_size))
    if context.tasker.stopping:
        return None
    if not result or not result.status.succeeded or not reader.page_complete():
        issues = reader.unread_fields()
        if details.failure:
            issues.append("detail:" + details.failure)
        raise ValueError("背包当前可见页未读全：" + ", ".join(issues))
    if not reader.party_complete() and not reader.at_bottom():
        raise ValueError("背包扫描未到达底部且整队卡片未读全")
    return reader.result()


def read_bag_party(context, language, catalog):
    """Read the collection through its resource graph; leave it open."""
    park_bag_cursor(context)
    return read_preset_pages(BagPresetReader(context, language, catalog))
