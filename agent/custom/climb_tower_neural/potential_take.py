"""Take the chosen card through the Pipeline and name the page that replaced its offer."""
from dataclasses import dataclass

from custom.climb_tower.climb_tower_potential.context import Potential

from . import ui_flow
from .pages import TOWER_PAGES, classify
from .potential_reading import POTENTIAL_NODE, NeuralPotentialContext, name_roi
from .ui_flow import HIT, with_frame_context


@dataclass
class PendingPotentialTake:
    """One chosen card of an accepted offer, until the Pipeline confirms its receipt."""
    potential: Potential
    data: NeuralPotentialContext
    tracker: object
    offer_id: str | None = None
    pipeline_failure: dict | None = None


def commit_potential_take(runtime, pending: PendingPotentialTake, confirmation: str):
    """Publish this Take's confirmed transition to its model and evidence consumers."""
    session = runtime.session
    if session.pending_take is not pending:
        return False
    pending.tracker.selected(pending.potential)
    pending.tracker.close_potential_page()
    session.pending_take = None
    purchase = session.pending_drink_purchase
    if purchase is not None:
        purchase.observe_return(confirmation)
    enhancement = session.pending_enhancement
    if enhancement is not None and pending.data.params.potential_source == "enhance":
        enhancement.reward_taken = True
    runtime.collector.selection_confirmed("potential_page_transition")
    return True


def finish_potential_take(screen, pending, *, record_selection):
    """Return the page that replaced the offer, or None.

    No card is read again. The place of the Take button tells which card is selected. An accepted
    click makes the button disappear for about two seconds, even when another offer follows, so an
    offer seen after that is a new one.
    """
    target = pending.potential
    selected = offer_left = False
    confirmation = None

    def target_button():
        buttons = screen.get_select_button()
        left, right = target.x_bound
        return buttons[0] if buttons and left <= buttons[0][0] <= right else None

    def select(_image):
        if target_button() is not None:
            return None
        # The raised card's level row crosses the old title. Click the artwork instead.
        x, _, width, _ = name_roi(target)
        return [x + width // 2 - 30, 260, 60, 40]

    def take(_image):
        nonlocal selected
        button = target_button()
        if button is not None and not selected:
            selected = True
            record_selection()
        return button

    def gone(_image):
        nonlocal offer_left, confirmation
        page = classify(screen.context, screen.image, TOWER_PAGES)
        offer_left = offer_left or page != "potential"
        if page is None or not offer_left:
            return None
        confirmation = page
        return HIT

    def missed(_image):
        return None if offer_left else target_button()

    observers = {"点击选中": select, "选中补点等待": select, "选中补点": select, "拿走": take,
                 "确认拿走": gone, "拿走补点等待": missed, "拿走补点": missed}
    task = ui_flow.run_observed_task(screen.context, POTENTIAL_NODE + "选中",
        {POTENTIAL_NODE + name: with_frame_context(screen, observer) for name, observer in observers.items()})
    if screen.context.tasker.stopping:
        return None
    if confirmation is None or not task or not task.status.succeeded:
        pending.pipeline_failure = dict(ui_flow.failed_pipeline_step(screen.context, task),
            selection_confirmed=selected, transition_confirmed=confirmation is not None)
        return None
    return confirmation
