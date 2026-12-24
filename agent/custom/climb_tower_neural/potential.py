"""Read, score, and refresh the neural tower's potential offers."""
from dataclasses import dataclass

from custom.climb_tower.climb_tower_potential.handler_default import ChoosePotentialHandler
from custom.climb_tower.climb_tower_potential.main import ChoosePotentialRecognition
from utils import logger as logger_module

from . import ui_flow
from .critic.environment import sim
from .name_matching import clean_name
from .observation import ObservationTracker
from .pages import POTENTIAL_OFFER_NODE
from .potential_holdings import PotentialObservationIncomplete
from .potential_identity import bind_offer_cards
from .potential_reading import (
    POTENTIAL_NODE, NeuralPotentialContext, NeuralPotentialInteractor,
    card_signature, potential_levels_valid, preload_potential_offer, read_recommendations,
)
from .potential_take import PendingPotentialTake
from .ui_flow import HIT, read_until, with_frame_context


logger = logger_module.get_logger(__name__)


@dataclass(slots=True)
class PotentialRefreshRequest:
    """Keep the offer and its wallet correction for one Pipeline refresh."""
    handler: "ModelPotentialHandler"
    tracker: ObservationTracker
    confirmed: bool = False

    def execute(self, context):
        if self.confirmed:
            return True
        self.handler.screen.context = context
        self.confirmed = self.handler.refresh()
        self.tracker.observe_potential_refresh_wallet(self.handler.data.current_coin)
        return self.confirmed

    def restored_offer(self, tracker):
        return self.handler.data if self.confirmed and self.tracker is tracker else None


def read_potential_offer(runtime, context, image, handler_type):
    """Read or resume one complete offer before route or model decisions."""
    tracker = runtime.require_tracker()
    refresh = runtime.session.pending_potential_refresh
    data = refresh.restored_offer(tracker) if refresh is not None else None
    screen = NeuralPotentialInteractor(context, on_wallet=runtime.observe_wallet)
    screen.image = image
    if data is None:
        data = NeuralPotentialContext(params=ChoosePotentialRecognition._get_params(context, POTENTIAL_OFFER_NODE))

        missing = []

        def preload(_image):
            nonlocal missing
            missing = preload_potential_offer(screen, data)
            return True if not missing else None

        if read_until(context, with_frame_context(screen, preload), initial_image=image) is None:
            if context.tasker.stopping:
                raise PotentialObservationIncomplete("任务已停止")
            if data.current_coin < 0:
                logger.debug("潜能预读钱包未确认 %s", screen.wallet_regions)
            raise PotentialObservationIncomplete(
                f"潜能预读未确认：{'、'.join(missing)}（品质框 {data.potential_count}，"
                f"钱包 {data.current_coin}，刷新费 {data.refresh_cost}）")
        data.reward_source = tracker.route.reward_source(data)
    handler = handler_type(screen, data, runtime)
    handler.read_potentials_info()
    return handler


def publish_potential_choice(runtime, handler):
    """Leave one pending operation for the Pipeline: a paid refresh or a take."""
    potential = handler.choose_potential()
    if potential is None:
        runtime.session.pending_potential_refresh = PotentialRefreshRequest(handler, runtime.require_tracker())
    else:
        runtime.session.pending_potential_refresh = None
        handler.cache_potential_data(potential)
    return True


class ModelPotentialHandler(ChoosePotentialHandler):
    offer_id = None  # Only a recorded offer has a research link.

    def __init__(self, interactor, data, runtime):
        super().__init__(interactor, data)
        self.runtime = runtime

    def refresh(self):
        if self.screen.context.tasker.stopping:
            return False
        old_coin = self.data.current_coin
        expected_coin = old_coin - self.data.refresh_cost
        wallet_changed = False
        result = None

        def retryable():
            return self.data.refresh_cost > 0 and old_coin >= 0 and not wallet_changed

        def read_coin():
            nonlocal wallet_changed
            coin = self.screen.get_current_coin()
            if coin >= 0 and coin != old_coin:
                wallet_changed = True
            # A paid refresh changes the wallet even if its cards never finish loading.
            if coin == expected_coin:
                self.data.current_coin = coin
            return coin

        def confirmed(_image):
            nonlocal result
            coin = read_coin()
            if coin == expected_coin:
                rarities = self.screen.get_potentials_rarity(self.data.core_potential)
                if len(rarities) == self.data.potential_count:
                    result = coin, rarities
                    return HIT
            return None

        def unchanged():
            return retryable() and read_coin() == old_coin and not wallet_changed

        def retry(_image):
            if unchanged():
                hits = self.screen._recognize(POTENTIAL_NODE + "点击刷新")
                return list(hits[0].box) if hits else None
            return None

        task = ui_flow.run_observed_task(self.screen.context, POTENTIAL_NODE + "点击刷新", {
            POTENTIAL_NODE + "确认刷新": with_frame_context(self.screen, confirmed),
            POTENTIAL_NODE + "刷新补点等待": with_frame_context(self.screen,
                lambda _image: HIT if unchanged() else None),
            POTENTIAL_NODE + "刷新补点": with_frame_context(self.screen, retry),
        })
        if result is not None and task and task.status.succeeded and not self.screen.context.tasker.stopping:
            self.data.current_coin, self.data.potential_rarities = result
            self.data.refresh_count += 1
            return True
        logger.debug("Potential refresh remains unconfirmed: expected=%s", expected_coin)
        return False

    def read_potentials_info(self):
        last_error = PotentialObservationIncomplete("当前潜能页的卡片布局仍未完整识别")

        def observed(_image):
            nonlocal last_error
            rarities = self.screen.get_potentials_rarity(self.data.core_potential)
            if rarities != self.data.potential_rarities:
                last_error = PotentialObservationIncomplete("当前潜能布局与预读页面尚未一致")
                self.runtime.logger.debug("Potential layout remains unconfirmed: expected=%s actual=%s",
                    self.data.potential_rarities, rarities)
                return None
            if self.screen.get_current_coin() != self.data.current_coin:
                last_error = PotentialObservationIncomplete("当前潜能钱包与预读页面尚未一致")
                return None
            if self.data.refresh_button and self.screen.get_refresh_cost() != self.data.refresh_cost:
                last_error = PotentialObservationIncomplete("当前潜能刷新费用与预读页面尚未一致")
                return None
            self.initialize_potentials()
            try:
                self._read_potentials_info()
            except PotentialObservationIncomplete as error:
                last_error = error
                self.runtime.logger.debug("Potential page incomplete: %(error)s", {"error": error})
                return None
            return True

        result = read_until(self.screen.context, with_frame_context(self.screen, observed),
                            initial_image=self.screen.image)
        if self.screen.context.tasker.stopping:
            raise PotentialObservationIncomplete("任务已停止")
        if result is not None:
            return
        raise last_error

    def _read_potentials_info(self):
        tracker = self.runtime.require_tracker()
        read_recommendations(self.screen, self.data.potentials)
        self._update_names()
        self._update_levels()
        for potential in self.data.potentials:
            if not clean_name(potential.name):
                raise PotentialObservationIncomplete("本帧潜能名称为空，等待下一帧识别")
            if not self.data.core_potential and not potential_levels_valid(
                    potential.old_level, potential.new_level, self.data.params.potential_source):
                raise PotentialObservationIncomplete(
                    f"本帧潜能等级未完整识别：{potential.name} {potential.old_level}→{potential.new_level}")
        self.data.offer_bindings = bind_offer_cards(self.screen, tracker, self.data.potentials,
            self.data.params.selected_potential_offset,
            single_role=not self.data.core_potential and self.data.params.potential_source != "enhance")

    def choose_potential(self):
        """Return the selected card, or None when the model pays for a refresh."""
        tracker = self.runtime.require_tracker()
        if not tracker.decision_route_ready and not tracker.event_reward_page:
            raise PotentialObservationIncomplete("当前路线位置未确认，无法进行模型决策",
                reason="route_position_unconfirmed")
        cards = self.data.potentials
        if self.data.core_potential:
            return next((card for card, binding in zip(cards, self.data.bindings)
                         if binding.item["target_level"] > 0), cards[0])
        # The simulator's refresh is available only at the price and wallet on this page.
        actions = tuple(action for action in sim.legal_actions(tracker.state) if action.kind == "SELECT"
                        or (self.data.refreshable and action.price == self.data.refresh_cost))
        labels = {action: cards[action.index - 1].name for action in actions if action.kind == "SELECT"}
        action = tracker.choose(actions, labels).action
        return None if action.kind == "REROLL" else cards[action.index - 1]

    def cache_potential_data(self, potential):
        signature = tuple(card_signature(binding.item, card.rarity, card.old_level, card.new_level)
                          for binding, card in zip(self.data.bindings, self.data.potentials))
        self.runtime.session.pending_take = PendingPotentialTake(
            potential, self.data, self.runtime.require_tracker(), signature, offer_id=self.offer_id)
