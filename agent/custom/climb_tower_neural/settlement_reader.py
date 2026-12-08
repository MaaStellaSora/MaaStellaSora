"""Neural settlement observations, followed by the existing note-tab scan."""
from copy import deepcopy

from maa.custom_action import CustomAction
from maa.define import BoxAndScoreResult

from custom.climb_tower.climb_tower_record_scan import (
    LEVEL_NODE, LOOP_NODE, POTENTIAL_LOCATION_NODE, POTENTIAL_RECOGNITION_NODE, RecordScanAction,
)
from .interactor import Interactor
from .note_bag import OPEN_SKILLS
from .ocr_number import assess_ocr_number
from .settlement_counts import check_potential_counts
from .ui_flow import read_until


def configure_settlement_tab(context):
    """Keep the settlement ROI while reusing the active resource's skill-tab label."""
    expected = context.get_node_data(OPEN_SKILLS)["recognition"]["param"]["expected"]
    context.override_pipeline({
        "星塔_神经网络_结算切秘纹页": {"recognition": {"param": {"expected": expected}}},
    })


class SettlementReader(CustomAction):
    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def run(self, context, argv):
        collector = self.runtime.collector
        context = collector.context(context)
        observed = {}
            with collector.capture("settlement") as read:
            image = Interactor.capture(context)
            if context.tasker.stopping:
                return False
            level, parts = -1, []
            first, count_conflicts = True, []

            def observe(context, frame):
                nonlocal level, parts, first
                if not first:
                    ready = context.run_recognition("星塔_记录界面_读取数值_agent", frame)
                    if not ready or not ready.hit:
                        return None
                first = False
                screen = Interactor(context)
                screen.image = frame
                level = screen._read_number(LEVEL_NODE)
                observed.update(record_level=level if level >= 0 else None, record_level_complete=level >= 0,
                                **self._read_potential_counts(context, frame))
                for conflict in observed["potential_counts_conflicts"]:
                    if conflict not in count_conflicts:
                        count_conflicts.append(conflict)
                if count_conflicts:
                    observed["potential_counts_conflicts"] = list(count_conflicts)
                    observed["potential_counts_complete"] = False
                    for conflict in count_conflicts:
                        observed["potential_counts"][conflict["ui_position"] - 1] = None
                parts = observed["potential_counts"] if observed["potential_counts_complete"] else []
                return True if level >= 0 and parts else None

                observed["read_id"] = read.read_id
        finally:
            self._observed.reset(token)
            read_until(context, observe, initial_image=image)
            if context.tasker.stopping:
                return False
            if not observed["potential_counts_complete"]:
                collector.logger.warning(
                    "$agent.custom.action.climb_tower_neural.settlement_potential_counts_unconfirmed")
            if RecordScanAction._is_options_active(context, LOOP_NODE):
                attach = (context.get_node_data(LOOP_NODE) or {}).get("attach", {})
                attach.update(record_level=level, potential_count=sum(parts) if parts else -1)
                context.override_pipeline({LOOP_NODE: {"attach": attach}})
        collector.settlement_result = observed
        collector.emit("settlement_observed", **observed)
        return True

        if (observed := self._observed.get()) is not None:
            observed.update(record_level=level if level >= 0 else None, record_level_complete=level >= 0)
    def _read_potential_counts(self, context, image):
        # Detect text inside Maa's anchored numeric ROIs first. Decoding the
        # entire narrow ROI as one line can lower confidence on clear digits.
        location = context.run_recognition(POTENTIAL_LOCATION_NODE, image)
        anchors = sorted((item for item in location.filtered_results
                          if isinstance(item, BoxAndScoreResult)), key=lambda item: item.box[0]) if location else []
        params = (context.get_node_data(POTENTIAL_RECOGNITION_NODE) or {}).get("recognition", {}).get("param", {})
        fields = self.runtime.collector.owned_fields()
        parts, ocr_conflicts = [None, None, None], {}
        if len(anchors) == 3:
            offset = params.get("roi_offset", [0, 0, 0, 0])
            rois = []
            for anchor in anchors:
                roi = [value + shift for value, shift in zip(anchor.box, offset)]
                # The icon's right rim can become a leading "1" with the
                # original one-pixel gap. Retain the configured right edge.
                left = max(roi[0], anchor.box[0] + anchor.box[2] + 2)
                rois.append([left, roi[1], roi[0] + roi[2] - left, roi[3]])
            for index, roi in enumerate(rois):
                parts[index], _, conflicts = self._read_settlement_number(context, image, params, roi)
                if conflicts:
                    ocr_conflicts[index] = conflicts
            checked = check_potential_counts(parts, fields)
            retry = {index for index, value in enumerate(parts) if value is None}
            retry.update(item["ui_position"] - 1 for item in checked["potential_counts_conflicts"])
            for index in sorted(retry - ocr_conflicts.keys()):
                if context.tasker.stopping:
                    break
                value, _, conflicts = self._read_settlement_number(
                    context, image, params, rois[index], detect=False)
                readings = {v for v in (parts[index], value, *conflicts) if v is not None}
                if len(readings) > 1:
                    ocr_conflicts[index] = sorted(readings)
                    parts[index] = None
                elif value is not None:
                    parts[index] = value
        checked = check_potential_counts(parts, fields)
        if ocr_conflicts:
            checked["potential_counts_conflicts"].extend(
                dict(ui_position=index + 1, observed_values=list(values), reason="independent_ocr_conflict")
                for index, values in sorted(ocr_conflicts.items()))
            checked["potential_counts_complete"] = False
        return dict(checked, potential_counts_order="ui_position_order", potential_count_roles=None)

    @staticmethod
    def _read_settlement_number(context, image, params, roi, *, detect=True):
        node = POTENTIAL_RECOGNITION_NODE + ("__结算数字" if detect else "__结算数字重读")
        params = dict(deepcopy(params), roi=list(roi), roi_offset=[0, 0, 0, 0],
                      only_rec=not detect, replace=[], expected=["^[0-9]+$"], threshold=.85)
        result = context.run_recognition(node, image, {
            node: {"recognition": {"type": "OCR", "param": params},
                   "attach": dict(source_node=POTENTIAL_RECOGNITION_NODE, source_roi=list(roi),
                                  preprocessing="text_detection" if detect else "single_line")}})
        return assess_ocr_number(result)


class SettlementNotes(CustomAction):
    """Read the tab selected by Pipeline; saving remains in the original graph."""

    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

    def run(self, context, argv):
        if context.tasker.stopping:
            return False
        if self.runtime.session.run_confirmed:
            self.runtime.note_decisions.settlement(context, Interactor.capture(context))
        return not context.tasker.stopping
