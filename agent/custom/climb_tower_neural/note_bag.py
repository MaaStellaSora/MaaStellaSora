"""Read the actual note-detail list through Maa's existing bag navigation."""
from dataclasses import dataclass, field

import numpy as np

from .note_inventory import complete_in_scope, unresolved_melodies
from .interactor import Interactor, failed_pipeline_step
from .bag_navigation import SKILLS_READY

from .note_bag_reader import merge_bag_note_pages, read_bag_note_page
from .note_setup_reader import read_bag_requirements, read_bag_skill_page
from .note_ocr import OCR_RULES, normalize_image, read_inventory, retain_read_conflicts
from .pages import BAG_RETURN_PAGES, classify


OPEN_SKILLS = "星塔_背包_打开秘纹技能_agent"


@dataclass(frozen=True)
class BagInventoryRead:
    observation: dict | None
    returned_frame: np.ndarray | None = field(repr=False, compare=False)
    navigation_failure: dict | None = None

    @property
    def restored(self):
        return self.returned_frame is not None

    @property
    def page(self):
        if self.observation is not None:
            return "bag_skill" if self.observation.get("layout") == "bag_skill" else "bag_detail"
        return None

    @property
    def complete(self):
        return bool(self.observation and self.observation.get("complete"))

    @property
    def usable_counts(self):
        observation = self.observation or {}
        unread = unresolved_melodies(observation)
        return {key: value for key, value in observation.get("counts", {}).items() if key not in unread}


@dataclass(frozen=True)
class BagSetupRead:
    setup: dict | None
    inventory: BagInventoryRead


def _inventory_observation(pages, expected_melodies, requirements, bar_observation):
    repeated = [dict(row, source=f"bag_requirement:{index}")
                for index, row in enumerate(requirements)]
    if bar_observation is not None:
        repeated.extend(dict(row, source="bag_inventory_bar")
                        for row in bar_observation.get("readings", ()))
        if not bar_observation.get("bar_present", False):
            repeated.append(dict(melody=None, current=None, kind="skipped", source="bag_inventory_bar",
                reason=bar_observation.get("bar_reason"), alternative="bag_note_details_and_requirements", raw=[]))
    if not (pages or repeated):
        return None
    observation = merge_bag_note_pages(pages, expected_melodies, repeated=repeated)
    if not pages:
        observation.update(layout="bag_skill", visible_melodies=list(dict.fromkeys(
            row["melody"] for row in repeated if row.get("melody") and row.get("kind") != "skipped")))
        if bar_observation is not None:
            observation.update(bar_present=bar_observation.get("bar_present", False),
                               bar_reason=bar_observation.get("bar_reason"))
    observation.update(requirement_readings=requirements, bar_observation=bar_observation)
    return observation


def _returned_page(context, frame, source_page):
    if source_page == "bag":
        ready = context.run_recognition(SKILLS_READY, frame)
        return bool(ready and ready.hit)
    return source_page in BAG_RETURN_PAGES and classify(context, frame, candidates=BAG_RETURN_PAGES) == source_page


def _read_inventory_navigation(context, expected_melodies, *, observe_skills=None, tower=None, concertos=(),
                               source_page="bag"):
    """Observe inventory pages while Pipeline owns navigation and page traversal."""
    expected = tuple(dict.fromkeys(expected_melodies))
    required = set(expected)
    pages, requirements = [], []
    bar = observation = page = None
    outer_conflicts, detail_checked = set(), set()
    previous = None
    done = False
    returned_frame = None
    prefix = "星塔_神经网络_背包音符_"
    marker = [0, 0, 1, 1]

    def skills(ctx, frame):
        nonlocal requirements, bar, observation
        image = normalize_image(frame) if frame.shape[:2] != (720, 1280) else frame
        setup = observe_skills(ctx, image) if observe_skills is not None else None
        current = list(setup["requirement_readings"]) if setup is not None else read_bag_requirements(ctx, image, concertos)
        conflicts = (observation or {}).get("conflicts", ())
        current.extend(row for row in requirements if row.get("melody") in conflicts and row not in current)
        requirements = current
        bar = retain_read_conflicts(bar, read_inventory(ctx, image, "bag", tower=tower))
        observation = _inventory_observation(pages, expected, requirements, bar)
        # Counts absent from the skill page belong to the detail pass.
        visible = required.intersection(observation["visible_melodies"])
        ready = bar["bar_present"] and complete_in_scope(observation, visible)
        return marker if ready and (setup is None or setup["complete"]) else None

    def needs_detail(ctx, frame):
        nonlocal outer_conflicts
        outer_conflicts = set((observation or {}).get("conflicts", ())) & required
        if observation is None or unresolved_melodies(observation) & required:
            return marker
        return None

    def detail(ctx, frame):
        nonlocal page
        image = normalize_image(frame) if frame.shape[:2] != (720, 1280) else frame
        page = retain_read_conflicts(page, read_bag_note_page(ctx, image))
        return marker if page.get("complete", True) else None

    def collect(ctx, frame):
        nonlocal observation, previous, done, page
        if page is None:
            done = True
            return marker
        pages.append(page)
        observation = _inventory_observation(pages, expected, requirements, bar)
        detail_checked.update(row["melody"] for row in page["readings"]
            if row.get("melody") and row.get("current") is not None)
        unresolved = unresolved_melodies(observation) & required
        signature = tuple((item.get("melody"), item.get("current"), item.get("kind"))
            for item in page["readings"])
        done = (not unresolved - (outer_conflicts & detail_checked)
            or signature == previous or len(pages) >= OCR_RULES["bag_detail"]["maximum_pages"])
        previous, page = signature, None
        return marker

    def returned(ctx, frame):
        nonlocal returned_frame
        # Before the first skill read the original bag tab is also a valid
        # return point. The preset initializer owns closing that bag.
        if _returned_page(ctx, frame, source_page) or (
                source_page == "bag" and observation is None and classify(ctx, frame, candidates={"bag"}) == "bag"):
            returned_frame = frame
            return marker
        return None

    entry = prefix + ("进入技能" if observe_skills is not None else "盘中")
    task = Interactor.run_observed_task(context, entry, {
        prefix + "技能数量": skills,
        prefix + "需要详情": needs_detail,
        prefix + "详情数量": detail,
        prefix + "合并详情": collect,
        prefix + "详情完成": lambda ctx, frame: marker if done else None,
        prefix + "返回": returned,
    })
    failure = None
    if observe_skills is None and not context.tasker.stopping and (observation is None or returned_frame is None):
        failure = failed_pipeline_step(context, task, bag_opened=prefix + "已开包", skills_visible=prefix + "技能页")
    return BagInventoryRead(observation, returned_frame, failure)


def read_full_inventory(context, expected_melodies, *, logger, concertos=(), source_page=None):
    """A known offer stays the return target even if its button disappears during capture."""
    try:
        if source_page is None:
            source_page = classify(context, Interactor.capture(context), candidates=BAG_RETURN_PAGES)
        return _read_inventory_navigation(context, expected_melodies, concertos=concertos, source_page=source_page)
    except Exception:
        logger.debug("Note inventory read failed", exc_info=True)
        frame = None
        if source_page and not context.tasker.stopping:
            frame = Interactor.observe_frame(context, "星塔_神经网络_交互_等待",
                lambda ctx, image: image if _returned_page(ctx, image, source_page) else None)
        return BagInventoryRead(None, frame, dict(read_error=True))


def read_setup_inventory(context, expected_melodies, *, tower):
    """Read first-offer concert settings and counts in the same bag traversal."""
    observed = None

    def skills(ctx, image):
        nonlocal observed
        observed = read_bag_skill_page(ctx, image)
        return observed

    inventory = _read_inventory_navigation(context, expected_melodies, observe_skills=skills, tower=tower)
    if context.tasker.stopping or observed is None:
        return BagSetupRead(None, inventory)
    observed = dict(observed)
    observed.pop("requirement_readings")
    observed.update(inventory=inventory.observation, inventory_complete=inventory.complete)
    return BagSetupRead(observed, inventory)
