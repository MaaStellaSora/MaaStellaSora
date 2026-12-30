"""The neural task's runtime: one loaded model, the current run, and the services they share."""
from pathlib import Path
import math

from utils.logger import get_logger

from .bag_setup import FirstOfferBag
from .log_filter import ModelLogFilter
from .joint.runtime import JointRuntime
from .language import catalog_name_field, configured_language
from .local_ocr import LocalOcrRouter
from .observation import ObservationTracker
from .sampling_data import SamplingCollector
from .scoring import DEFAULT_CONCERTO_WEIGHT
from .session import RunSession
from .value_model import ValueModel
from .note_decision import NoteDecisionInventory
from .note_runtime import NoteRuntime


_STOP_MESSAGES = {
    "bag_not_opened": "$agent.custom.action.climb_tower_neural.bag_open_failed",
    "bag_preset_unconfirmed": "$agent.custom.action.climb_tower_neural.preset_read_failed",
    "bag_preset_empty": "$agent.custom.action.climb_tower_neural.preset_empty",
    "bag_return_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_return_failed",
    "model_start_unavailable": "$agent.custom.action.climb_tower_neural.run_start_unconfirmed",
    "potential_observation_incomplete": "$agent.custom.action.climb_tower_neural.potential_observation_incomplete",
    "route_position_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "potential_refresh_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_refresh_failed",
    "potential_take_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_take_failed",
    "shop_navigation_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "shop_observation_incomplete": "$agent.custom.action.climb_tower_neural.shop_observation_incomplete",
    "shop_route_unresolved": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_model_inputs_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_action_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_action_failed",
    "event_choice_unconfirmed": "$agent.custom.action.climb_tower_neural.event_choice_unconfirmed",
    "event_transition_unconfirmed": "$agent.custom.action.climb_tower_neural.event_transition_failed",
    "event_observation_incomplete": "$agent.custom.action.climb_tower_neural.event_observation_incomplete",
    "event_mapping_unavailable": "$agent.custom.action.climb_tower_neural.event_mapping_unavailable",
    "event_model_inputs_unconfirmed": "$agent.custom.action.climb_tower_neural.event_state_unconfirmed",
}
_SHOP_ACTION_MESSAGES = {
    "open_shop_confirmation": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "restock_confirmation": "$agent.custom.action.climb_tower_neural.shop_refresh_failed",
    "enhance_confirmation": "$agent.custom.action.climb_tower_neural.shop_enhance_failed",
    "purchase_confirmation": "$agent.custom.action.climb_tower_neural.shop_purchase_failed",
}


class ValueModelRuntime:
    def __init__(self, app_dir):
        self.app_dir = Path(app_dir).resolve()
        self.logger = get_logger(__name__)
        self.ui_logs = ModelLogFilter()
        self.session = RunSession()
        self.collector = SamplingCollector(self.app_dir, get_logger(f"{__package__}.sampling"), session=self.session)
        self.task_open = False
        self.model = None
        self.joint = None  # Loaded with the model.
        self.confirmed_preset = None
        self.local_ocr = LocalOcrRouter(self.app_dir, self.logger)
        self.notes = NoteRuntime(self)
        self.note_decisions = NoteDecisionInventory(self.notes, self.logger)
        self.reset_run()

    def wrap_context(self, context):
        local_ocr = getattr(self, "local_ocr", None)
        return context if local_ocr is None else local_ocr.wrap_context(context)

    def select_model(self, options):
        value = options.get("concerto_weight", "")
        if isinstance(value, str) and not value.strip():
            value = DEFAULT_CONCERTO_WEIGHT
        try:
            weight = float(value)
            if isinstance(value, bool) or not math.isfinite(weight):
                raise ValueError(value)
        except (TypeError, ValueError):
            self.logger.error("$agent.custom.action.climb_tower_neural.concerto_invalid", {"value": value})
            return False
        self.logger.info("$agent.custom.action.climb_tower_neural.concerto_selected", {"weight": weight})
        try:
            if self.model is None:
                self.joint = JointRuntime(self)
                self.model = ValueModel(joint=self.joint)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.joint_load_failed", {"error": str(error)})
            return False
        self.model.concerto_weight = weight
        return True

    def observe_wallet(self, reading):
        """Publish the UI's final wallet result before optional research storage."""
        observation = self.session.observe_wallet(reading)
        self.collector.record_wallet(observation)
        return observation

    def stop_model(self, context, reason, *, phase, missing=(), **observed):
        """Leave the current page in place when its model input cannot be confirmed."""
        message = _STOP_MESSAGES.get(reason, "$agent.custom.action.climb_tower_neural.model_observation_failed")
        variables = {}
        if reason == "potential_take_unconfirmed":
            variables["name"] = self.session.pending_take.potential.name
        elif reason == "model_start_unavailable" and "first_potential" in missing:
            message = "$agent.custom.action.climb_tower_neural.preset_not_read"
        elif reason == "shop_action_unconfirmed":
            message = _SHOP_ACTION_MESSAGES.get(missing[0], "$agent.custom.action.climb_tower_neural.shop_action_failed")
        self.session.pending_take = None
        self.session.pending_potential_refresh = None
        self.logger.debug("Model stopped: phase=%s reason=%s missing=%s observed=%r",
            phase, reason, list(missing), observed)
        self.collector.emit("runtime_recovery", reason=reason, missing=list(missing),
            recovery_action="stop_task", continuation_basis=phase, continued=False, **observed)
        self.logger.error(message, variables)
        self.notes.finish(reason, final=True)
        self.collector.finish_run(reason, completion_observed=False)
        context.tasker.post_stop()

    def begin_task(self, context):
        self.task_open = True
        self.confirmed_preset = None
        self.reset_run()
        options = (context.get_node_data("星塔_神经网络_运行环境") or {}).get("attach", {})
        if not self.select_model(options):
            return False
        uploading = options.get("research_upload") is True
        self.collector.begin_task(configured_language(context), uploading=uploading,
                                  recording=uploading or options.get("research_recording", True),
                                  concerto_weight=self.model.concerto_weight, model_id=self.model.model_id)
        local_ocr = getattr(self, "local_ocr", None)
        if local_ocr is not None:
            local_ocr.activate(enabled=options.get("local_ocr") is True)
            if local_ocr.enabled:
                self.logger.info("$agent.custom.action.climb_tower_neural.hybrid_accel_enabled")
        return True

    def initialize_from_bag(self, context):
        """Initialize this fresh sweep at its blocking offer; only targets last across loops.

        Return the frame showing that offer again, or None once the task has stopped.
        """
        preset, image = FirstOfferBag(self, self.confirmed_preset).visit(context)
        if context.tasker.stopping:
            return None
        if image is None:
            self.stop_model(context, "bag_return_unconfirmed", phase="potential",
                missing=("original_potential_page",))
            return None
        try:
            tracker = ObservationTracker(preset, self.logger, self.model, self.collector)
            tracker.initialize_bag_inventory()
            self.tracker, self.confirmed_preset = tracker, preset
            self.collector.bind_preset(preset)
            self.collector.initialize_bag_inventory(preset)
            field = catalog_name_field(configured_language(context))
            targets = [sum(card["target_level"] for card in member["targets"]) for member in preset["party"]]
            self.logger.info("$agent.custom.action.climb_tower_neural.preset_loaded", {
                "party": " / ".join(member[field] for member in preset["party"]),
                "total": sum(targets), "potential_targets": " + ".join(map(str, targets)),
            })
        except (ValueError, RuntimeError, OSError) as exc:
            self.stop_model(context, "bag_preset_unconfirmed", phase="potential",
                missing=("confirmed_bag_preset",), observation_error=str(exc))
            return None
        self.fresh_entry = False
        return image

    def start_clicked(self, node, setup):
        if self.pending_start is not None:
            return
        self.collector.finish_at_boundary("new_game_started")
        run_id = self.session.prepare_run()
        self.collector.start_intent(node, run_id)
        self.pending_start = setup

    def confirm_start(self, context, evidence):
        """Commit the saved setup only once a real tower screen confirms entry."""
        if self.pending_start is None:
            return
        setup, self.pending_start = self.pending_start, None
        self.fresh_entry = True
        self.session.begin_run()
        self.joint.reset()
        self.collector.confirm_start(evidence)
        self.note_decisions.start(context, setup=setup)

    def ensure_tracker(self, context, page):
        if self.tracker is not None:
            return True
        if not context.tasker.stopping:
            missing = "first_potential" if self.fresh_entry else "confirmed_run_start"
            self.stop_model(context, "model_start_unavailable", phase=page, missing=(missing,))
        return False

    def require_tracker(self):
        if self.tracker is None:
            raise ValueError("本局尚未确认潜能预设。")
        return self.tracker

    def reset_run(self):
        """Forget the run and its start handshake; the model and the confirmed preset outlive it."""
        self.start_setup = None
        self.pending_start = None
        self.fresh_entry = False
        self.notes.reset()
        if self.joint is not None:
            self.joint.reset()
        self.session.reset()
        self.tracker = None

    def finish_sweep(self):
        """Close one sweep of the task's loop; the confirmed preset carries over to the next."""
        self.notes.finish("run_loop_boundary", final=True)
        self.collector.finish_at_boundary("loop_without_settlement")
        self.reset_run()

    def finish_task(self, reason, *, task_status=None):
        """Keep only the loaded model and the recorder service between tasks."""
        if not self.task_open:
            return
        local_ocr = getattr(self, "local_ocr", None)
        if local_ocr is not None:
            local_ocr.deactivate()
        self.notes.finish(reason, final=True)
        self.collector.end_task(reason, task_status=task_status)
        self.task_open = False
        self.reset_run()
        self.confirmed_preset = None
