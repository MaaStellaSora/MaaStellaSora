"""Read, score, and refresh the neural tower's potential offers."""
from dataclasses import dataclass, replace

from custom.climb_tower.climb_tower_potential.handler_default import ChoosePotentialHandler
from custom.climb_tower.climb_tower_potential.main import ChoosePotentialRecognition
from utils import logger as logger_module

from .interactor import Interactor
from .name_matching import clean_name
from .observation import ObservationTracker, PotentialObservationIncomplete, potential_levels_valid
from .potential_identity import bind_offer_cards
from .potential_adapter import available_potential_actions, prepare_core
from .potential_reading import (
    OBSERVED, POTENTIAL_NODE, NeuralPotentialContext, NeuralPotentialInteractor,
    card_signature, preload_potential_offer, read_recommendations,
)
from .potential_take import PendingPotentialTake
from .tower_sampling_collector import ObservedPotentialHandler
from .ui_flow import read_until, with_frame_context
from .critic.environment import Action, sim


logger = logger_module.get_logger(__name__)
POTENTIAL_OFFER_NODE = "星塔_节点_选择潜能_agent"


@dataclass(slots=True)
class PotentialRefreshRequest:
    """Keep the offer and its wallet correction for one Pipeline refresh."""
    handler: ObservedPotentialHandler
    tracker: ObservationTracker
    confirmed: bool = False

    def execute(self, context, collector):
        if self.confirmed:
            return True
        self.handler.screen.context = collector.context(context)
        self.confirmed = self.handler.refresh()
        self.tracker.observe_potential_refresh_wallet(self.handler.data.current_coin)
        return self.confirmed

    def restored_offer(self, tracker):
        return self.handler.data if self.confirmed and self.tracker is tracker else None


def read_potential_offer(runtime, context, image):
    """Read or resume one complete offer before route or model decisions."""
    tracker = runtime.require_tracker()
    refresh = runtime.pending_potential_refresh
    data = refresh.restored_offer(tracker) if refresh is not None else None
    screen = NeuralPotentialInteractor(context, on_wallet=runtime.observe_wallet)
    screen.image = image
    if data is None:
        data = NeuralPotentialContext(params=ChoosePotentialRecognition._get_params(context, POTENTIAL_OFFER_NODE))

        missing = []

        def preload(frame):
            nonlocal missing
            screen.image = frame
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
    data.params = replace(data.params, max_refresh_count=100000, reserved_coin=0)
    handler = ObservedPotentialHandler(ModelPotentialHandler(screen, data, runtime), runtime.collector)
    handler.read_potentials_info()
    return handler


def publish_potential_choice(runtime, handler):
    potential = handler.choose_potential()
    handler.handle_draw_data(potential)
    if potential is None and handler.data.refreshable:
        runtime.pending_potential_refresh = PotentialRefreshRequest(handler, runtime.require_tracker())
        return True
    if potential is None:
        raise PotentialObservationIncomplete("未能选出本页潜能")
    runtime.pending_potential_refresh = None
    handler.cache_potential_data(potential, offer_id=handler.offer_id)
    return True


class ModelPotentialHandler(ChoosePotentialHandler):
    def __init__(self, interactor, data, runtime):
        super().__init__(interactor, data)
        self.runtime = runtime
        self.decision_method = "official_policy"

    def refresh(self):
        if self.screen.context.tasker.stopping:
            return False
        old_coin = self.data.current_coin
        expected_coin = old_coin - self.data.refresh_cost
        wallet_changed = False
        result = None

        def retryable():
            return self.data.refresh_cost > 0 and old_coin >= 0 and not wallet_changed

        def read_coin(image):
            nonlocal wallet_changed
            self.screen.image = image
            coin = self.screen.get_current_coin()
            if coin >= 0 and coin != old_coin:
                wallet_changed = True
            # A paid refresh changes the wallet even if its cards never finish loading.
            if coin == expected_coin:
                self.data.current_coin = coin
            return coin

        def confirmed(image):
            nonlocal result
            coin = read_coin(image)
            if coin == expected_coin:
                rarities = self.screen.get_potentials_rarity(self.data.core_potential)
                if len(rarities) == self.data.potential_count:
                    result = coin, rarities
                    return OBSERVED
            return None

        def unchanged(image):
            return retryable() and read_coin(image) == old_coin and not wallet_changed

        def retry(image):
            if unchanged(image):
                hits = self.screen._recognize(POTENTIAL_NODE + "点击刷新")
                return list(hits[0].box) if hits else None
            return None

        task = Interactor.run_observed_task(self.screen.context, POTENTIAL_NODE + "点击刷新", {
            POTENTIAL_NODE + "确认刷新": with_frame_context(self.screen, confirmed),
            POTENTIAL_NODE + "刷新补点等待": with_frame_context(self.screen,
                lambda image: OBSERVED if unchanged(image) else None),
            POTENTIAL_NODE + "刷新补点": with_frame_context(self.screen, retry),
        })
        if result is not None and task and task.status.succeeded and not self.screen.context.tasker.stopping:
            self.data.current_coin, self.data.potential_rarities = result
            self.data.refresh_count += 1
            return True
        logger.debug("Potential refresh remains unconfirmed: expected=%s", expected_coin)
        return False

    def _update_recommended_potentials(self):
        boxes = read_recommendations(self.screen, self.data.potentials)
        if boxes:
            self.data.preset_available = boxes[0][1] < 300

    def read_potentials_info(self):
        last_error = PotentialObservationIncomplete("当前潜能页的卡片布局仍未完整识别")

        def observed(image):
            nonlocal last_error
            self.screen.image = image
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
        self._update_recommended_potentials()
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
        tracker = self.runtime.require_tracker()
        signature = self._page_signature()
        page_key = self._pending_page_key(signature)
        pending = getattr(self.runtime, "pending_take", None)
        if pending is not None and pending.tracker is tracker and pending.page_key == page_key:
            self.decision_method = pending.evidence.get("decision_method", "official_policy")
            return self.data.potentials[pending.potential.index]
        self.runtime.pending_take = None
        self.decision_method = "official_policy"
        if not tracker.decision_route_ready and not tracker.event_reward_page:
            raise PotentialObservationIncomplete("当前路线位置未确认，无法进行模型决策",
                reason="route_position_unconfirmed")
        if self.data.core_potential:
            candidates = tuple(Action("SELECT", index=i) for i in range(1, len(self.data.potentials) + 1))
            decision_context = self.runtime.decision_context("core", {
                "candidates": sim.to_jsonable(candidates),
                "visible_cards": [dict(ui_index=i, name=p.name, role=p.trekker.index + 1,
                                       target_level=self.data.bindings[i - 1].item["target_level"])
                                  for i, p in enumerate(self.data.potentials, 1)],
            })
            action = prepare_core(candidates, decision_context)
            self.decision_method = "core_target_rule"
            return self.data.potentials[action.index - 1]
        candidates = [Action("SELECT", index=i) for i in range(1, len(self.data.potentials) + 1)]
        if self.data.refresh_cost >= 0 and self.data.refreshable:
            candidates.append(Action("REROLL", price=self.data.refresh_cost))
        decision_context = self.runtime.decision_context("potential", {
            "candidates": sim.to_jsonable(candidates),
            "visible_cards": [dict(ui_index=i, name=p.name, role=p.trekker.index + 1,
                                   rarity=p.rarity, old_level=p.old_level, new_level=p.new_level)
                              for i, p in enumerate(self.data.potentials, 1)],
            "refresh_cost": self.data.refresh_cost,
        })
        actions = available_potential_actions(tracker.state, candidates)
        labels = {a: self.data.potentials[a.index-1].name
                  for a in actions if a.kind == "SELECT"}
        action = tracker.choose(actions, labels, decision_context=decision_context)
        self.decision_method = "model_policy"
        return None if action.kind == "REROLL" else self.data.potentials[action.index-1]

    def cache_potential_data(self, potential, *, offer_id=None):
        tracker = self.runtime.require_tracker()
        signature = self._page_signature()
        self.runtime.pending_take = PendingPotentialTake(
            potential, self.data.params.selected_potential_offset,
            self.data.params.potential_layouts, tracker, signature,
            self._pending_page_key(signature), data=self.data,
            evidence={"decision_method": self.decision_method}, offer_id=offer_id)

    def _page_signature(self):
        return tuple(card_signature(binding.item, p.rarity, p.old_level, p.new_level)
                     for binding, p in zip(self.data.bindings, self.data.potentials))

    def _pending_page_key(self, signature):
        return (self.data.params.potential_source, self.data.core_potential,
                self.data.current_coin, signature)
