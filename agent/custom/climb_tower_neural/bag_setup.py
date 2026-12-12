"""Preset and inventory evidence for one first-offer bag operation."""
from dataclasses import dataclass
from functools import partial

from .interactor import Interactor
from .pages import classify
from .paths import data_path
from .preset_tool import compile_bag_preset, read
from .bag_preset_scan import read_bag_party


PREFIX = "星塔_神经网络_背包初始化_"


@dataclass
class _BagInitialization:
    preset: dict | None


class BagInitializer:
    def __init__(self, runtime):
        self.runtime = runtime

    def _bag_missing(self, context, operation):
        runtime = self.runtime
        runtime.notes.read_unavailable("note_bag_not_opened")
        if operation.preset is None:
            runtime.stop_model(context, "bag_not_opened", phase="potential",
                missing=("confirmed_bag_preset",))
            return False
        runtime.collector.emit("note_bag_setup_observed", complete=False, reason="bag_not_opened")
        return not context.tasker.stopping

    def _read_preset(self, context, operation):
        runtime = self.runtime
        if operation.preset is not None:
            return True
        try:
            language = runtime.language(context)
            catalog = read(data_path("potential_name_catalog.json", module_root=runtime.root))
            party = read_bag_party(context, language, catalog)
            if context.tasker.stopping:
                return False
            preset = compile_bag_preset(party, language, catalog)
            if not any(card["target_level"] for member in preset["party"] for card in member["targets"]):
                runtime.stop_model(context, "bag_preset_empty", phase="bag", missing=("recommended_targets",))
                return False
            operation.preset = preset
        except (ValueError, RuntimeError, OSError) as exc:
            if not context.tasker.stopping:
                runtime.stop_model(context, "bag_preset_unconfirmed", phase="bag",
                    missing=("confirmed_bag_preset",), observation_error=str(exc))
            return False
        return not context.tasker.stopping

    def _read_notes(self, context, _operation):
        runtime = self.runtime
        if runtime.notes.observing:
            try:
                runtime.note_decisions.read_bag_setup(context)
            except Exception as exc:
                runtime.collector.emit("note_bag_setup_observed", complete=False, reason=str(exc))
                runtime.notes.read_unavailable("note_setup_incomplete")
        return not context.tasker.stopping

    def initialize(self, context, preset):
        """Bind the current preset scan to this invocation of the bag graph."""
        operation = _BagInitialization(preset)
        frame = None

        def returned(ctx, image):
            nonlocal frame
            if classify(ctx, image, candidates={"potential"}) == "potential":
                frame = (image,)
                return [0, 0, 1, 1]
            return None

        def observe(step, ctx):
            return step(self.runtime.collector.context(ctx), operation)

        actions = {PREFIX + node: partial(observe, step) for node, step in {
            "已打开": self._read_preset, "读音符": self._read_notes, "未打开": self._bag_missing,
        }.items()}
        Interactor.run_observed_task(context, PREFIX + "打开", {PREFIX + "原页": returned}, actions=actions)
        return operation.preset, frame
