"""Bind collection evidence to the bag scan's Pipeline nodes."""
import numpy as np

from .bag_cursor import park_bag_cursor
from .bag_navigation import CONTROLS, SKILLS_READY, _knob, _collection_tab, _click_target
from .bag_preset_card import read_detail_title
from .bag_preset_image import collection_visible, scrollbar_rows, selected_card
from .bag_preset_reader import BagPresetReader
from .interactor import Interactor
from .ui_flow import with_frame_context
from .name_matching import clean_name


PREFIX = "星塔_神经网络_背包预设_"
SCROLL_NODE = "星塔_神经网络_背包潜能_向下"
SCROLL_TOP_NODE = "星塔_神经网络_背包潜能_置顶"
HIT = [0, 0, 1, 1]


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
            center = _collection_tab(context, image, self.reader.language)
            self.switching = "collection_tab"
            return _click_target(center, self.reader.capture_size) if center else None
        for name, control in CONTROLS.items():
            try:
                knob = _knob(image, control["roi"])
            except ValueError:
                return None
            if knob["right"] != control["right"]:
                self.switching = name
                return _click_target(knob["center"], self.reader.capture_size)
        return None

    def switched(self, context, raw):
        image = self.reader.record_frame(raw)
        if self.switching == "collection_tab":
            return HIT if collection_visible(context, image) else None
        try:
            control = CONTROLS[self.switching]
            return HIT if _knob(image, control["roi"])["right"] == control["right"] else None
        except (ValueError, KeyError):
            return None

    def original(self, context, raw):
        image = self.reader.record_frame(raw)
        if self.switching == "collection_tab":
            skills = context.run_recognition(SKILLS_READY, image)
            center = _collection_tab(context, image, self.reader.language) if skills and skills.hit else None
        else:
            control = CONTROLS[self.switching]
            try:
                knob = _knob(image, control["roi"])
            except ValueError:
                return None
            center = knob["center"] if knob["right"] != control["right"] else None
        return _click_target(center, self.reader.capture_size) if center else None


class _ScrollEvidence:
    """Measure scrolling and remember the evidence used to stop scanning."""

    def __init__(self, reader):
        self.reader = reader
        self.before_top = reader.screenshot()
        reader.remember_view(self.before_top)
        self.top_steps = 0
        self.scrolls = 0
        self.stopped = False

    def at_top(self, _, raw):
        image = self.reader.record_frame(raw)
        rows = scrollbar_rows(image)
        viewport = np.s_[95:686, 352:944]
        unchanged = self.top_steps and np.mean(np.abs(image[viewport].astype(np.int16)
            - self.before_top[viewport].astype(np.int16))) < 1
        if len(rows) and rows.min() < 12 or unchanged or self.top_steps >= 7:
            self.reader.remember_view(image)
            return HIT
        return None

    def top_swipe(self, _, raw):
        self.before_top = self.reader.record_frame(raw)
        self.top_steps += 1
        return HIT

    def all_done(self, _context, _raw):
        return HIT if self.reader.party_complete() or self.stopped or self.scrolls >= 18 else None

    def swipe(self, _, raw):
        self.reader.remember_view(self.reader.record_frame(raw))
        self.scrolls += 1
        return HIT

    def shifted(self, _, raw):
        image = self.reader.record_frame(raw)
        shift = self.reader.apply_scroll(image)
        if shift is None:
            return None
        self.stopped = abs(shift) < 3
        return HIT


class _DetailEvidence:
    """Verify a selected card's title and the alternate-card fallback."""

    def __init__(self, reader):
        self.reader = reader
        self.target = None
        self.alternate = None
        self.old_title = ""
        self.previous_title = None

    def _title(self, image):
        return read_detail_title(self.reader.context, image)

    def _selected_title(self, image, box):
        if not selected_card(image, box):
            return None
        try:
            if abs(self.reader.view_shift(image)) >= 3:
                return None
        except ValueError:
            return None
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
            return None
        self.target = target
        self.old_title = clean_name(self._title(image), keep_long_vowel=True)
        self.alternate = None
        self._observe_title(None)
        if not self.old_title and not selected_card(image, target.box):
            return None
        return self._click_card(target.box)

    def detail_title(self, raw):
        image = self.reader.record_frame(raw)
        text = self._selected_title(image, self.target.box)
        key = clean_name(text, keep_long_vowel=True)
        valid = key and (key != self.old_title or self.target.matches_list_name(key))
        if not self._observe_title(key if valid else None):
            return None
        self.reader.confirm_detail(self.target, text, image)
        return HIT

    def alternate_target(self, _, raw):
        self.reader.record_frame(raw)
        candidate = self.reader.alternate_detail(self.target, self.old_title)
        if candidate is None:
            return None
        self.alternate = candidate
        self._observe_title(None)
        return self._click_card(candidate[0])

    def alternate_title(self, raw):
        image = self.reader.record_frame(raw)
        text = self._selected_title(image, self.alternate[0]) if self.alternate else None
        key = clean_name(text, keep_long_vowel=True)
        valid = key and key == self.alternate[1]
        if not self._observe_title(key if valid else None):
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
        "扫描完成": scroll.all_done, "滚动完成": scroll.shifted,
        "另选卡片": details.alternate_target,
    }.items()}
    observers.update({PREFIX + name: with_frame_context(reader, callback) for name, callback in {
        "读取页面": read_page, "详情目标": details.detail_target, "详情名称": details.detail_title,
        "返回目标卡": details.alternate_title,
    }.items()})
    observers.update({SCROLL_TOP_NODE: scroll.top_swipe, SCROLL_NODE: scroll.swipe})
    result = Interactor.run_observed_task(context, PREFIX + "准备显示", observers,
                                         overrides=_swipe_overrides(context, reader.capture_size))
    if context.tasker.stopping:
        return None
    if not result or not result.status.succeeded or not reader.page_complete():
        raise ValueError("背包当前可见页未读全：" + ", ".join(reader.unread_fields()))
    return reader.result()


def read_bag_party(context, language, catalog):
    """Read the collection through its resource graph; leave it open."""
    park_bag_cursor(context)
    return read_preset_pages(BagPresetReader(context, language, catalog))
