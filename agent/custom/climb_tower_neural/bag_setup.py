"""Read the preset and the opening note setup in one bag visit from the first offer."""
from . import ui_flow
from .bag_preset_scan import read_bag_party
from .language import configured_language
from .pages import classify
from .paths import data_path
from .preset_tool import compile_bag_preset, read


PREFIX = "星塔_神经网络_背包初始化_"


class FirstOfferBag:
    """Collect one visit's results; a preset confirmed by an earlier sweep is kept."""

    def __init__(self, runtime, preset):
        self.runtime = runtime
        self.preset = preset
        self.returned_frame = None

    def visit(self, context):
        """Return the preset and the frame that shows the offer again; either can be None."""
        ui_flow.run_observed_task(context, PREFIX + "打开", {PREFIX + "原页": self._returned}, actions={
            PREFIX + "已打开": self._read_preset,
            PREFIX + "读音符": self._read_notes,
            PREFIX + "未打开": self._bag_missing,
        })
        return self.preset, self.returned_frame

    def _returned(self, context, image):
        if classify(context, image, candidates={"potential"}, required="potential") != "potential":
            return None
        self.returned_frame = image
        return ui_flow.HIT

    def _bag_missing(self, context):
        runtime = self.runtime
        runtime.notes.read_unavailable("note_bag_not_opened")
        if self.preset is None:
            runtime.stop_model(context, "bag_not_opened", phase="potential",
                missing=("confirmed_bag_preset",))
            return False
        runtime.collector.emit("note_bag_setup_observed", complete=False, reason="bag_not_opened")
        return not context.tasker.stopping

    def _read_preset(self, context):
        runtime = self.runtime
        if self.preset is not None:
            return True
        try:
            language = configured_language(context)
            catalog = read(data_path("potential_name_catalog.json"))
            party = read_bag_party(context, language, catalog)
            if context.tasker.stopping:
                return False
            preset = compile_bag_preset(party, language, catalog)
            if not any(card["target_level"] for member in preset["party"] for card in member["targets"]):
                runtime.stop_model(context, "bag_preset_empty", phase="bag", missing=("recommended_targets",))
                return False
            self.preset = preset
        except (ValueError, RuntimeError, OSError) as exc:
            if not context.tasker.stopping:
                runtime.stop_model(context, "bag_preset_unconfirmed", phase="bag",
                    missing=("confirmed_bag_preset",), observation_error=str(exc))
            return False
        return not context.tasker.stopping

    def _read_notes(self, context):
        runtime = self.runtime
        try:
            runtime.note_decisions.read_bag_setup(context)
        except Exception as exc:
            runtime.collector.emit("note_bag_setup_observed", complete=False, reason=str(exc))
            runtime.notes.read_unavailable("note_setup_incomplete")
        return not context.tasker.stopping
