"""Read the actual note-detail list through Maa's existing bag navigation."""
from dataclasses import dataclass

from .note_inventory import unresolved_melodies
from .interactor import Interactor
from .bag_navigation import SKILLS_READY

from .note_bag_reader import merge_bag_note_pages, read_bag_note_page
from .note_cross_checks import collect_cross_checks
from .note_ocr import OCR_RULES, normalize_image, read_inventory, retain_read_conflicts
from .pages import BAG_RETURN_PAGES, classify


OPEN_SKILLS = "星塔_背包_打开秘纹技能_agent"


@dataclass(frozen=True)
class BagInventoryRead:
    observation: dict | None
    restored: bool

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


def _skill_counts_complete(bar, requirements, required):
    return bool(bar and bar.get("complete")) and not any(
        row.get("kind") != "skipped" and (row.get("melody") is None
            or row.get("melody") in required and (row.get("current") is None
                or row.get("conflicting_values"))) for row in requirements)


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
    observation.update(requirement_readings=requirements, bar_observation=bar_observation,
    observation.update(requirement_readings=requirements, bar_observation=bar_observation)
    return observation


def _read_inventory_navigation(context, expected_melodies, *, observe_skills=None, tower=None):
    """Observe inventory pages while Pipeline owns navigation and page traversal."""
    expected = tuple(dict.fromkeys(expected_melodies))
    required = set(expected)
    pages, requirements = [], []
    bar = observation = page = None
    outer_conflicts, detail_checked = set(), set()
    previous = None
    done = False
    restored = False
    close_bag = observe_skills is None
    source_page = "bag" if not close_bag else classify(
        context, Interactor.capture(context), candidates=BAG_RETURN_PAGES)
    prefix = "星塔_神经网络_背包音符_"
    marker = [0, 0, 1, 1]

    def skills(ctx, frame):
        nonlocal requirements, bar, observation
        image = normalize_image(frame) if frame.shape[:2] != (720, 1280) else frame
        setup = observe_skills(ctx, image) if observe_skills is not None else None
        current = list(setup["requirement_readings"]) if setup is not None else collect_cross_checks(ctx, image, "bag")
        conflicts = set((_inventory_observation([], expected, requirements, bar) or {}).get("conflicts", ()))
        current.extend(row for row in requirements if row.get("melody") in conflicts and row not in current)
        requirements = current
        bar = retain_read_conflicts(bar, read_inventory(ctx, image, "bag", tower=tower))
        observation = _inventory_observation(pages, expected, requirements, bar)
        complete = _skill_counts_complete(bar, requirements, required) and (setup is None or setup["complete"])
        return marker if complete else None

    def needs_detail(ctx, frame):
        nonlocal observation, outer_conflicts
        observation = _inventory_observation(pages, expected, requirements, bar)
        outer_conflicts = set((observation or {}).get("conflicts", ())) & required
        if observation is None or observation["missing"] or outer_conflicts:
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
        unresolved = set(observation["missing"]) | (set(observation["conflicts"]) & required)
        signature = tuple((item.get("melody"), item.get("current"), item.get("kind"))
            for item in page["readings"])
        done = (not unresolved - (outer_conflicts & detail_checked)
            or signature == previous or len(pages) >= OCR_RULES["bag_detail"]["maximum_pages"])
        previous, page = signature, None
        return marker

    def returned(ctx, frame):
        nonlocal restored
        ready = ctx.run_recognition(SKILLS_READY, frame) if not close_bag else None
        restored = (source_page in BAG_RETURN_PAGES and classify(
            ctx, frame, candidates=BAG_RETURN_PAGES) == source_page) if close_bag else bool(ready and ready.hit)
        return marker if restored else None

    entry = prefix + ("盘中" if close_bag else "首局")
    Interactor.run_observed_task(context, entry, {
        prefix + "技能数量": skills,
        prefix + "需要详情": needs_detail,
        prefix + "详情数量": detail,
        prefix + "合并详情": collect,
        prefix + "详情完成": lambda ctx, frame: marker if done else None,
        prefix + "返回": returned,
    })
    return BagInventoryRead(observation, restored)


def read_full_inventory(context, expected_melodies, *, logger):
    """Read from a tower page and report whether its bag navigation returned."""
    try:
        return _read_inventory_navigation(context, expected_melodies)
    except Exception:
        logger.debug("Note inventory read failed", exc_info=True)
        return BagInventoryRead(None, False)


def read_setup_inventory(context, expected_melodies, *, tower):
    """Read first-offer concert settings and counts in the same bag traversal."""
    from .note_setup_reader import read_bag_skill_page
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
