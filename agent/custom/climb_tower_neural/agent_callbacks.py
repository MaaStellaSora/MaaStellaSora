"""Maa callbacks: reuse official flows and select the model only for its mode."""
from functools import partial
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from .interactor import Interactor
from custom.climb_tower.climb_tower_preparation import AscensionPreparation
from custom.climb_tower.climb_tower_loop import HOME_NODE_OFF, HOME_NODE_ON
from . import RuntimeCallback
from .event_callbacks import Event, EventPrepare, NoteEventClick

from .language import SUPPORTED_LANGUAGES
from .note_decision import observe_potential_reward
from .note_page_reader import PreparedNoteStart
from .observation import PotentialObservationIncomplete
from .potential import POTENTIAL_OFFER_NODE, publish_potential_choice, read_potential_offer
from .potential_reading import NeuralPotentialInteractor
from .potential_take import commit_potential_take, finish_potential_take
from .shop import ShopTerminalDeparture, run_model_shop
from .settlement_reader import SettlementNotes, SettlementReader, configure_settlement_tab
from .tower_sampling_collector import record_potential_selection


class Preparation(RuntimeCallback, AscensionPreparation):
    def run(self, context, argv):
        if not self.runtime.settings.get("enabled", True):
            self.runtime.stop_model(context, "model_disabled", phase="preparation")
            return False
        if self.runtime.language(context) not in SUPPORTED_LANGUAGES:
            self.runtime.logger.error("$agent.custom.action.climb_tower_neural.preset_language_unsupported")
            return False
        environment = context.get_node_data("星塔_神经网络_运行环境") or {}
        if not environment.get("attach", {}).get("native_windows", False):
            self.runtime.logger.error("$agent.custom.action.climb_tower_neural.unsupported_controller")
            return False
        with self.runtime.ui_logs.scope():
            result = super().run(context, argv)
        if not result:
            return False
        configure_settlement_tab(context)
        return self.runtime.begin_task(context) is not False


class TowerLoop(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        self.runtime.close_run_at_boundary("run_loop_boundary", "loop_without_settlement")
        self.runtime.reset_run()
        context.override_pipeline(HOME_NODE_ON)
        # This task stops at its requested sweep count, independent of OCR at settlement.
        settings = (context.get_node_data(argv.node_name) or {}).get("attach", {})
        remaining = settings.get("loop_count", 1) - 1
        if remaining > 0:
            context.override_pipeline({argv.node_name: {"attach": {**settings, "loop_count": remaining}}})
            context.override_pipeline(HOME_NODE_OFF)
            self.runtime.logger.info("$agent.custom.action.climb_tower_loop.run.tower_run_completed",
                                     {"loop_count": remaining})
        else:
            self.runtime.logger.info("$agent.custom.action.climb_tower_loop.run.tower_completed")
        return True


class PotentialPrepare(RuntimeCallback, CustomAction):
    """Read one offer, reconcile notes, and publish the model's choice."""
    def run(self, context, argv):
        context = self.runtime.collector.context(context)
        self.runtime.confirm_start(context, argv.node_name)
        frame = [Interactor.capture(context)]
        if not self.runtime.ensure_tracker(context, "potential", returned_frame=frame):
            return False
        if frame[0] is None:
            frame[0] = Interactor.capture(context)
        source = (context.get_node_data(POTENTIAL_OFFER_NODE) or {}).get("attach", {}).get("potential_source", "default")
        try:
            if source != "default":
                restored, navigated = self.runtime.note_decisions.prepare_decision_inventory(
                    context, frame[0], "potential")
                if not restored:
                    raise PotentialObservationIncomplete("音符背包返回潜能页面尚未确认")
                if navigated:
                    frame[0] = Interactor.capture(context)
            with self.runtime.ui_logs.scope(), self.runtime.collector.reads.capture("potential_callback"):
                handler = read_potential_offer(self.runtime, context, frame[0])
                tracker = self.runtime.require_tracker()
                session = self.runtime.session
                enhancement = session.pending_enhancement
                if enhancement is not None and handler.data.params.potential_source == "enhance":
                    enhancement.observe_reward(tracker, handler.data)
                else:
                    tracker.open_page(handler.data, drink=session.pending_drink_purchase)
                if source == "default":
                    restored, _ = observe_potential_reward(self.runtime, handler.screen, core=handler.data.core_potential)
                    if not restored:
                        raise PotentialObservationIncomplete("本次战斗的音符库存或返回潜能页面尚未确认")
                return not context.tasker.stopping and publish_potential_choice(self.runtime, handler)
        except (PotentialObservationIncomplete, ValueError) as error:
            self.runtime.logger.debug("Potential page incomplete: %(error)s", {"error": error})
            if not context.tasker.stopping:
                self.runtime.stop_model(context, getattr(error, "reason", "potential_observation_incomplete"),
                    phase="potential", missing=("complete_potential_model_input",), observation_error=str(error))
            return False


class Potential(RuntimeCallback, CustomRecognition):
    def analyze(self, context, argv):
        refresh = self.runtime.pending_potential_refresh
        refresh_requested = refresh is not None and not refresh.confirmed
        if (context.get_node_data(argv.node_name) or {}).get("attach", {}).get("refresh_requested"):
            ready = refresh_requested and not context.tasker.stopping
            return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if ready else None, detail={})
        pending = self.runtime.pending_take
        box = None
        if not context.tasker.stopping:
            if refresh_requested:
                box = [0, 0, 1, 1]
            elif pending is not None:
                box = pending.potential.box
        return CustomRecognition.AnalyzeResult(box=box, detail={})


class PotentialRefresh(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        pending = self.runtime.pending_potential_refresh
        if pending is None or context.tasker.stopping:
            return False
        succeeded = pending.execute(context, self.runtime.collector)
        if not succeeded:
            self.runtime.pending_potential_refresh = None
            if not context.tasker.stopping:
                self.runtime.stop_model(context, "potential_refresh_unconfirmed", phase="potential_refresh",
                    missing=("confirmed_refreshed_potential_page",))
        return succeeded


class PotentialTake(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        context = self.runtime.collector.context(context)
        pending = self.runtime.pending_take
        if pending is None or context.tasker.stopping:
            return False
        screen = NeuralPotentialInteractor(context, on_wallet=self.runtime.observe_wallet)
        confirm_selection = partial(record_potential_selection, self.runtime.collector, pending)
        with self.runtime.collector.reads.capture("potential_take"):
            result = finish_potential_take(screen, pending, confirm_selection=confirm_selection)
        if result:
            return commit_potential_take(self.runtime, pending)
        if not context.tasker.stopping and self.runtime.collector.enabled:
            selection = self.runtime.collector.rewards.selection_snapshot() or {}
            self.runtime.collector.emit("potential_take_unresolved", reason="take_transition_unconfirmed",
                operation_confirmed=False, offer_id=selection.get("offer_id"),
                operation_id=selection.get("operation_id"), reward_chain_id=selection.get("reward_chain_id"))
        if not context.tasker.stopping:
            self.runtime.stop_model(context, "potential_take_unconfirmed", phase="potential_take",
                missing=("confirmed_potential_take",), pipeline_failure=pending.evidence.get("pipeline_failure"))
        return False


class Shop(RuntimeCallback, CustomAction):
    @staticmethod
    def _init_data(context, node_name):
        from .shop_ui.context import ShopContext, ShopParams

        attachment = (context.get_node_data(node_name) or {}).get("attach", {})
        return ShopContext(ShopParams(**attachment))

    def run(self, context, argv):
        context = self.runtime.collector.context(context)
        self.runtime.confirm_start(context, argv.node_name)
        self.runtime.notes.enter_shop()
        self.runtime.collector.shop_entered(argv.node_name)
        with self.runtime.collector.defer_finish(), self.runtime.ui_logs.scope():
            try:
                if not self.runtime.ensure_tracker(context, "shop"):
                    return False
                return run_model_shop(self, context, argv, self.runtime)
            except ValueError as error:
                self.runtime.stop_model(context, "shop_model_inputs_unconfirmed", phase="shop",
                    missing=["joint_model_input"], observed_error=str(error))
                return False
            finally:
                self.runtime.notes.after_shop()


class NoteStart(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        if context.tasker.stopping:
            return False
        setup = None
        if self.runtime.notes.enabled:
            setup = self.runtime.note_decisions.read_start_setup(context, context.tasker.controller.cached_image, argv.node_name)
        if context.tasker.stopping:
            return False
        self.runtime.start_setup = PreparedNoteStart(setup)
        return True


class NoteStartSent(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        prepared = self.runtime.start_setup
        self.runtime.start_setup = None
        if prepared is None or context.tasker.stopping:
            return False
        self.runtime.start_clicked("星塔_编队秘纹_agent", prepared)
        return True


class NoteContinue(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        if context.tasker.stopping:
            return False
        self.runtime.confirm_start(context, argv.node_name)
        image = Interactor.capture(context)
        if context.tasker.stopping:
            return False
        self.runtime.note_decisions.observe_result(context, image)
        return not context.tasker.stopping


class NoteFinishResult(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        return not context.tasker.stopping and self.runtime.note_decisions.finish_result(context)


class NoteScene(RuntimeCallback, CustomAction):
    def run(self, context, argv):
        self.runtime.confirm_start(context, argv.node_name)
        return True
