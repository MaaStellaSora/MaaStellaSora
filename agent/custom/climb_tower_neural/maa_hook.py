"""Agent runtime. Register callbacks without modifying official classes."""
from copy import deepcopy
from pathlib import Path
import json
import math

from utils.logger import get_logger

from .bag_setup import BagInitializer
from .log_filter import ModelLogFilter
from .language import catalog_name_field, normalize_language
from .observation import ObservationTracker
from .sampling_data import SamplingCollector
from .session import RunSession
from .paths import data_path
from .value_model import ValueModel
from .note_decision import NoteDecisionInventory
from .note_runtime import NoteRuntime
from .event_policy import EventPolicy
from .sample_upload import SampleUpload


_STOP_MESSAGES = {
    "model_disabled": "$agent.custom.action.climb_tower_neural.model_disabled",
    "bag_not_opened": "$agent.custom.action.climb_tower_neural.bag_open_failed",
    "bag_preset_unconfirmed": "$agent.custom.action.climb_tower_neural.preset_read_failed",
    "bag_preset_empty": "$agent.custom.action.climb_tower_neural.preset_empty",
    "bag_return_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_return_failed",
    "model_start_unavailable": "$agent.custom.action.climb_tower_neural.run_start_unconfirmed",
    "potential_return_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_return_failed",
    "potential_observation_incomplete": "$agent.custom.action.climb_tower_neural.potential_observation_incomplete",
    "route_position_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "pool_catalogue_incomplete": "$agent.custom.action.climb_tower_neural.pool_catalogue_incomplete",
    "potential_refresh_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_refresh_failed",
    "potential_take_unconfirmed": "$agent.custom.action.climb_tower_neural.potential_take_failed",
    "shop_navigation_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_navigation_failed",
    "shop_observation_incomplete": "$agent.custom.action.climb_tower_neural.shop_observation_incomplete",
    "shop_route_unresolved": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_model_inputs_unconfirmed": "$agent.custom.action.climb_tower_neural.route_position_unconfirmed",
    "shop_action_unconfirmed": "$agent.custom.action.climb_tower_neural.shop_action_failed",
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
    def __init__(self, root, app_dir):
        self.root = Path(root)
        self.app_dir = Path(app_dir).resolve()
        self.settings = json.loads(data_path("config.json", module_root=self.root).read_text(encoding="utf-8-sig"))
        self.logger = get_logger(__name__)
        self.ui_logs = ModelLogFilter()
        self.session = RunSession()
        self.collector = SamplingCollector(
            self.app_dir, get_logger(f"{__package__}.sampling"),
            session=self.session,
        )
        self.task_open = False
        self.collection_enabled = self.collector.enabled
        self.collector.enabled = False
        self.model = None
        self.joint = None
        self.event_policy = EventPolicy()
        self.tracker = None
        self.confirmed_preset = None
        self.pending_take = None
        self.pending_potential_refresh = None
        self.shop_terminal_departure = False
        self.start_setup = None
        self.pending_start = None
        self.fresh_entry = False
        self.notes = NoteRuntime(self)
        self.note_decisions = NoteDecisionInventory(self.notes, self.logger)
        self.bag_initializer = BagInitializer(self)

    @property
    def concerto_weight(self):
        return self.model.concerto_weight if self.model is not None else 0.0

    @property
    def requires_notes(self):
        return self.task_open

    def _load_model(self):
        if self.model is None:
            self.model = ValueModel(self.root)
        return self.model

    def select_model(self, options):
        value = options.get("concerto_weight", "0")
        if isinstance(value, str) and not value.strip():
            value = "0"
        try:
            weight = float(value)
            if isinstance(value, bool) or not math.isfinite(weight):
                raise ValueError(value)
        except (TypeError, ValueError):
            self.logger.error("$agent.custom.action.climb_tower_neural.concerto_invalid", {"value": value})
            return False
        self.joint = None
        self.logger.info("$agent.custom.action.climb_tower_neural.concerto_selected", {"weight": weight})
        try:
            from .joint.runtime import JointRuntime

            model = self._load_model()
            self.joint = JointRuntime(self)
            model.configure_task(weight, self.joint)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            self.logger.error("$agent.custom.action.climb_tower_neural.joint_load_failed", {"error": str(error)})
            return False
        return True

    def observe_wallet(self, reading):
        """Publish the UI's final wallet result before optional research storage."""
        values = dict(reading)
        native_reco_id = values.pop("native_reco_id", None)
        observation = self.session.observe_wallet(values)
        self.collector.record_wallet(observation, native_reco_id=native_reco_id)
        return observation

    def requested(self, context):
        node = context.get_node_data("星塔_节点_选择潜能_agent") or {}
        return node.get("attach", {}).get("handler") == "value_model"

    def model_ready(self, context):
        return self.requested(context) and self.tracker is not None and self.confirmed_preset is not None

    @property
    def policy_mode(self):
        return "model" if self.tracker is not None and self.confirmed_preset is not None else "awaiting_preset"

    def stop_model(self, context, reason, *, phase, missing=(), **observed):
        """Leave the current page in place when its model input cannot be confirmed."""
        message = _STOP_MESSAGES.get(reason, "$agent.custom.action.climb_tower_neural.model_observation_failed")
        variables = {}
        if reason == "potential_take_unconfirmed":
            variables["name"] = self.pending_take.potential.name
        elif reason == "model_start_unavailable" and "first_potential" in missing:
            message = "$agent.custom.action.climb_tower_neural.preset_not_read"
        elif reason in ("shop_model_inputs_unconfirmed", "event_model_inputs_unconfirmed"):
            if "complete_pool_catalogue" in missing:
                message = "$agent.custom.action.climb_tower_neural.pool_catalogue_incomplete"
        elif reason == "shop_observation_incomplete" and "model_state" in missing:
            message = "$agent.custom.action.climb_tower_neural.model_observation_failed"
        elif reason == "shop_action_unconfirmed":
            message = _SHOP_ACTION_MESSAGES.get(missing[0], "$agent.custom.action.climb_tower_neural.shop_action_failed")
        self.pending_take = None
        self.pending_potential_refresh = None
        self.logger.debug("Model stopped: phase=%s reason=%s missing=%s observed=%r",
            phase, reason, list(missing), observed)
        self.collector.emit("runtime_recovery", reason=reason, missing=list(missing),
            recovery_action="stop_task", continuation_basis=phase, policy_mode=self.policy_mode,
            model_decision_recorded=False, continued=False, **observed)
        self.logger.error(message, variables)
        self.notes.finish(reason, final=True)
        self.collector.finish_run(reason, completion_observed=False)
        context.tasker.post_stop()

    def begin_task(self, context):
        self.task_open = self.requested(context)
        self.confirmed_preset = None
        if self.collector.upload is not None:
            self.collector.upload.set_consent(False)
        self.notes.finish("task_restart", final=True)
        self.notes.reset()
        self.session.reset()
        node = context.get_node_data("星塔_节点_选择潜能_agent") or {}
        options = (context.get_node_data("星塔_神经网络_运行环境") or {}).get("attach", {})
        if not self.select_model(options):
            return False
        upload_requested = options.get("research_upload") is True
        recording_enabled = bool(self.collection_enabled and self.requested(context)
                                 and (upload_requested or options.get("research_recording", True)))
        self.collector.begin_task(self.language(context), node.get("attach", {}).get("handler"),
                                  concerto_weight=self.concerto_weight, model_id=self.model.model_id,
                                  recording_enabled=recording_enabled)
        if self.collector.enabled and upload_requested:
            try:
                if self.collector.upload is None:
                    self.collector.upload = SampleUpload(self.app_dir, self.root, self.collector.directory,
                                                         self.collector.logger)
                self.collector.upload.set_consent(True)
                self.collector.upload.start()
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.collector.upload = None
                # Private settings may contain credentials; the reason is enough for diagnostics.
                self.logger.debug("Research uploader configuration unavailable (%s)", type(error).__name__)
        self.tracker = None
        self.pending_take = None
        self.pending_potential_refresh = None
        self.start_setup = None
        self.pending_start = None
        self.fresh_entry = False
        return True

    @staticmethod
    def language(context):
        node = context.get_node_data("星塔_节点_进行对话选择_agent") or {}
        language = node.get("attach", {}).get("lang_type", "cn")
        return normalize_language(language)

    def initialize_from_bag(self, context, *, returned_frame=None):
        """Initialize this fresh sweep at its blocking offer; only targets last across loops."""
        page = "potential"
        language = self.language(context)
        preset = self.confirmed_preset
        if preset is None or self.notes.observing:
            if returned_frame is not None:
                returned_frame[:] = [None]
            preset, returned_to_offer = self.bag_initializer.initialize(context, preset)
            if context.tasker.stopping:
                return False
            if returned_to_offer is None:
                self.stop_model(context, "bag_return_unconfirmed", phase=page,
                    missing=("original_potential_page",))
                return False
            if returned_frame is not None:
                returned_frame[:] = returned_to_offer
        try:
            tracker = ObservationTracker(preset, self.logger, self._load_model(), self.collector,
                                         session=self.session)
            tracker.initialize_bag_inventory()
            self.tracker, self.confirmed_preset = tracker, preset
            self.collector.bind_preset(preset, tracker.name_index)
            self.collector.initialize_bag_inventory(preset)
            field = catalog_name_field(language)
            targets = [sum(card["target_level"] for card in member["targets"]) for member in preset["party"]]
            self.logger.info("$agent.custom.action.climb_tower_neural.preset_loaded", {
                "party": " / ".join(member[field] for member in preset["party"]),
                "total": sum(targets), "potential_targets": " + ".join(map(str, targets)),
            })
        except (ValueError, RuntimeError, OSError) as exc:
            self.stop_model(context, "bag_preset_unconfirmed", phase=page,
                missing=("confirmed_bag_preset",), observation_error=str(exc))
            return False
        self.fresh_entry = False
        return True

    def start_clicked(self, node, prepared):
        if self.pending_start is not None:
            return
        self.collector.finish_at_boundary("new_game_started")
        run_id = self.session.prepare_run()
        self.collector.start_intent(node, run_id)
        self.pending_start = prepared

    def confirm_start(self, context, evidence):
        """Commit the saved setup only once a real tower screen confirms entry."""
        if self.pending_start is None:
            return
        prepared = self.pending_start
        self.pending_start = None
        self.fresh_entry = True
        self.session.begin_run()
        if self.joint is not None:
            self.joint.reset()
        self.collector.confirm_start(evidence)
        self.note_decisions.start(context, setup=prepared.setup)

    def ensure_tracker(self, context, page="tower", *, returned_frame=None):
        """Keep the callback frame, replacing it only after first-offer bag navigation."""
        if not self.requested(context):
            return False
        if self.fresh_entry and page == "potential":
            return self.initialize_from_bag(context, returned_frame=returned_frame)
        if self.model_ready(context):
            return True
        if not context.tasker.stopping:
            missing = "first_potential" if self.fresh_entry else "confirmed_run_start"
            self.stop_model(context, "model_start_unavailable", phase=page, missing=(missing,))
        return False

    def require_tracker(self):
        if self.tracker is None:
            raise ValueError("本局尚未确认潜能预设。")
        return self.tracker

    def decision_context(self, kind, payload):
        """Keep the visible decision inputs isolated from later UI updates."""
        observed = self.notes.input_status()
        if self.joint is not None:
            payload = self.joint.decision_context(kind, payload)
        return deepcopy(dict(payload, kind=kind, note_observation=observed))

    def prepare_shop_menu(self, state, candidates, shelf, *, enhancement_cost):
        observed = self.notes.input_status()
        return self.model.prepare_shop(state, candidates, shelf, self.notes.purchase_inventory(),
            enhancement_cost=enhancement_cost,
            note_observation_reason=observed.get("reason"))

    def reset_run(self):
        self.pending_take = None
        self.pending_potential_refresh = None
        self.start_setup = None
        self.pending_start = None
        self.fresh_entry = False
        self.notes.reset()
        if self.joint is not None:
            self.joint.reset()
        self.session.reset()
        self.tracker = None
        self.collector.tracker = None

    def close_run_at_boundary(self, reason, archive_reason):
        self.notes.finish(reason, final=True)
        self.collector.finish_at_boundary(archive_reason)

    def finish_task(self, reason, *, task_status=None):
        """Keep only the loaded model and the recorder service between tasks."""
        if not self.task_open:
            return
        collector = self.collector
        if task_status is None:
            self.close_run_at_boundary(reason, reason)
        else:
            self.notes.finish(reason if collector.enabled else "task_restart", final=True)
            if collector.enabled:
                collector.finish_at_boundary("task_ended_without_settlement", task_status=task_status)
                collector.emit("task_end", **task_status)
        self.task_open = False
        self.reset_run()
        self.confirmed_preset = None
        collector.enabled = False
