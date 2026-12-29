"""Settlement navigation stays in Pipeline; listeners only record."""
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "agent"))
from custom.climb_tower_neural import sampling_events, settlement_reader, ui_flow
from custom.climb_tower_neural.maa_hook import ValueModelRuntime
from custom.climb_tower_neural.sampling_data import SamplingCollector


class TowerNeuralTerminalFlowTests(unittest.TestCase):
    def test_result_prompt_excludes_dialogue_and_yields_to_the_calling_pipeline(self):
        assets = Path(__file__).resolve().parents[3] / "assets"
        task = json.loads((assets / "interface/tasks/climb_tower_neural.json").read_text(encoding="utf-8"))
        close = "星塔_点击空白处关闭_agent"
        entry = task["task"][0]["pipeline_override"][close]
        prompt, = entry["recognition"]["param"]["all_of"]
        for region, label, dialogue in (("base", "点击空白处继续", "接下来的路也请继续"),
                                        ("jp", "タップして続ける", "深夜まで仕事を続けること！"),
                                        ("tw", "點選空白處繼續", "接下來的路也請繼續")):
            path = assets / "resource" / region / "pipeline/climb_tower/climb_tower_neural_note.json"
            patterns = json.loads(path.read_text(encoding="utf-8"))[prompt]["recognition"]["param"]["expected"]
            self.assertTrue(any(re.search(pattern, label) for pattern in patterns))
            self.assertFalse(any(re.search(pattern, dialogue) for pattern in patterns))

        path = assets / "resource/base/pipeline/climb_tower/climb_tower_neural_interaction.json"
        nodes = json.loads(path.read_text(encoding="utf-8"))
        verify, changed = entry["next"]
        click, fallback = nodes[verify]["next"]
        self.assertEqual(changed, fallback)
        for step in (verify, click):
            self.assertEqual(nodes[step]["recognition"]["param"]["all_of"], [close])
        self.assertIn("星塔_节点_进入对话_agent", nodes[changed]["recognition"]["param"]["any_of"])
        self.assertEqual(nodes[changed]["action"]["type"], "DoNothing")
        self.assertFalse(nodes[changed].get("next"))
        self.assertEqual(nodes[click]["action"]["type"], "Click")

    def test_settlement_graph_uses_regional_text_and_reader_does_not_click(self):
        root = Path(__file__).resolve().parents[3]
        filename = "pipeline/climb_tower/climb_tower_neural_settlement.json"
        base = json.loads((root / "assets/resource/base" / filename).read_text(encoding="utf-8"))
        jp = json.loads((root / "assets/resource/jp" / filename).read_text(encoding="utf-8"))
        tw = json.loads((root / "assets/resource/tw" / filename).read_text(encoding="utf-8"))
        switch = "星塔_神经网络_结算切秘纹页"
        waiting = "星塔_神经网络_结算等待秘纹验收"
        verify = "星塔_神经网络_结算秘纹验收"
        save = "星塔_神经网络_结算保存"
        task = json.loads((root / "assets/interface/tasks/climb_tower_neural.json").read_text(encoding="utf-8"))
        overrides = task["task"][0]["pipeline_override"]
        scan = overrides["星塔_记录界面_读取数值_agent"]
        self.assertEqual((scan["next"], scan["on_error"]), ([switch], [verify]))
        self.assertEqual((base[switch]["next"], base[switch]["on_error"]), ([waiting], [waiting]))
        self.assertEqual(base[waiting]["next"], [verify])
        self.assertEqual(base[waiting]["timeout"], 6000)
        self.assertNotIn("on_error", base[waiting])
        self.assertEqual(base[verify]["next"], [save])
        self.assertNotIn("星塔_保存记录_agent", overrides)
        self.assertEqual(base["星塔_神经网络_结算保存可见"]["recognition"]["param"]["any_of"],
                         ["星塔_保存记录_agent", "星塔_神经网络_结算保存图形"])
        self.assertEqual(scan["recognition"], base[verify]["recognition"])
        self.assertEqual(scan["recognition"], base[save]["recognition"])
        for region, label in ((base, "秘纹技能"), (jp, "ロスレコスキル"), (tw, "祕紋技能")):
            pattern, = region[switch]["recognition"]["param"]["expected"]
            self.assertRegex(label, pattern)
        runtime = SimpleNamespace(notes=SimpleNamespace(observes_inventory=True), note_decisions=Mock(), tracker=None)
        context = Mock(tasker=SimpleNamespace(stopping=False))
        with patch.object(ui_flow, "capture", return_value="frame"):
            self.assertTrue(settlement_reader.SettlementNotes(runtime).run(context, None))
        runtime.note_decisions.settlement.assert_called_once_with(context, "frame")
        context.run_task.assert_not_called()
        context.override_pipeline.assert_not_called()

    def test_settlement_suggests_balanced_moves_only_after_the_final_read(self):
        from tower_model_fixtures import deployment_preset, sample_party
        from custom.climb_tower_neural.joint.runtime import JointRuntime
        from custom.climb_tower_neural.note_catalog import note_ids
        from custom.climb_tower_neural.observation import ObservationTracker

        runtime = ValueModelRuntime(Path(__file__).resolve().parents[3])
        runtime.logger = Mock()
        runtime.joint = JointRuntime(runtime)
        cards = [dict(role=1, potential_id=i, name_zh_cn=name, rarity_class="rare", target_level=t, level=l)
                 for i, (name, t, l) in enumerate((("铃音满满", 2, 3), ("雪风中的鼓舞", 6, 5)), 1)]
        party = sample_party()
        for member in party:
            member.update(name_zh_cn="小禾（圣夜）", character_id=member["role"])
        party[0]["targets"][:2] = cards
        preset = deployment_preset(name="test", language="cn", party=party, initial_inventory=cards)
        runtime.tracker = ObservationTracker(preset, runtime.logger, Mock())
        runtime.tracker.initialize_bag_inventory()
        before = runtime.tracker.state
        # Two concertos share the same threshold. Five exchanged notes improve both.
        runtime.notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        runtime.notes.setup = dict(main_discs=[dict(slot=1, id=214037), dict(slot=2, id=214042)])
        counts = dict.fromkeys(note_ids(), 0)
        counts.update(melody_of_skill=20, melody_of_terra=25, melody_of_stamina=5)
        final = dict(counts=counts, complete=True, bar_present=True)
        context = Mock(tasker=SimpleNamespace(stopping=False))
        with patch.object(ui_flow, "capture", return_value="frame"), patch(
                "custom.climb_tower_neural.note_decision.read_settlement_page", return_value=(final, dict(complete=True))):
            self.assertTrue(settlement_reader.SettlementNotes(runtime).run(context, None))
        lines = runtime.logger.info.call_args.args[1]["lines"]
        self.assertEqual(lines.count(r"  \u000a"), 6)  # Two totals and four changes below the title.
        self.assertIn("↓ 小禾（圣夜）·铃音满满: Lv.3 -> Lv.2 (-1)", lines)
        self.assertIn("↑ 小禾（圣夜）·雪风中的鼓舞: Lv.5 -> Lv.6 (+1)", lines)
        self.assertIn("11 -> 22", lines)
        self.assertIn("5/15", lines)
        self.assertIn("体力之音: 5 -> 0 (-5)", lines)
        self.assertIn("技巧之音: 20 -> 25 (+5)", lines)
        self.assertIs(runtime.tracker.state, before)
        self.assertEqual(runtime.notes.inventory.snapshot["counts"], counts)
        runtime.notes.setup["concertos"] = [{}] * 5  # Five shown, only four have known requirements.
        self.assertIsNone(runtime.joint.settlement_adjustments()[1])

    def test_missing_settlement_frames_leave_counts_unknown_and_allow_saving(self):
        runtime = ValueModelRuntime(Path(__file__).resolve().parents[3])
        runtime.notes.ledger.begin_run(dict(counts={}, complete=True), "光土")
        context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
        with patch.object(ui_flow, "observe_frame", return_value=None), patch.object(runtime.notes.records, "emit") as emit:
            self.assertTrue(settlement_reader.SettlementReader(runtime).run(context, None))
            self.assertEqual(runtime.collector.settlement_result["potential_counts"], [None] * 3)
            self.assertFalse(runtime.collector.settlement_result["record_level_complete"])
            self.assertTrue(settlement_reader.SettlementNotes(runtime).run(context, None))
        self.assertEqual(emit.call_args.args, ("note_settlement_observed",))
        self.assertFalse(emit.call_args.kwargs["complete"])
        self.assertIsNone(emit.call_args.kwargs["counts"])

    def test_listeners_do_not_commit_event_and_stop_keeps_framework_status(self):
        collector = Mock(recording=True)
        sampling_events.TowerContextSink(collector).on_raw_notification(None,
            "Node.Action.Succeeded", {"name": "星塔_节点_进行对话选择_agent"})
        collector.event_clicked.assert_not_called()
        runtime = ValueModelRuntime.__new__(ValueModelRuntime)
        runtime.collector = collector
        runtime.notes = Mock()
        runtime.task_open = True
        runtime.reset_run = Mock()
        sink = sampling_events.TowerTaskSink(runtime)
        sink.task_id = 7
        sink.on_raw_notification(SimpleNamespace(stopping=False), "Tasker.Task.Succeeded",
                                 {"task_id": 7, "reason": "cancelled"})
        status = {"status": "stopped", "framework_status": "succeeded"}
        collector.end_task.assert_called_once_with("task_end", task_status=status)
        runtime.notes.finish.assert_called_once_with("task_end", final=True)

        recorder, calls = SamplingCollector.__new__(SamplingCollector), Mock()
        recorder.enabled, recorder.finish_at_boundary, recorder.emit = True, calls.boundary, calls.emit
        calls.emit.return_value = None
        recorder.end_task("task_end", task_status=status)
        recorder.end_task("task_end", task_status=status)  # Recording ended with the first call.
        self.assertEqual(calls.mock_calls, [
            call.boundary("task_ended_without_settlement", task_status=status), call.emit("task_end", **status)])

    def test_pipeline_bridge_shares_one_slot_and_releases_it_on_error(self):
        context = Mock(tasker=SimpleNamespace(stopping=False))
        handler = ui_flow.FrameObservation()
        action_handler = ui_flow.PipelineAction()
        observe = Mock(return_value=[10, 20, 30, 40])
        action = Mock(return_value=True)
        slots = []

        def run_task(entry, overrides):
            self.assertEqual(entry, "entry")
            self.assertEqual(overrides["frame"]["post_delay"], 500)
            params = overrides["frame"]["recognition"]["param"]
            self.assertEqual(params["custom_recognition"], ui_flow.FRAME_RECOGNITION)
            slot = params["custom_recognition_param"]
            slots.append(slot)
            action_params = overrides["action"]["action"]["param"]
            self.assertEqual(action_params["custom_action"], ui_flow.PIPELINE_ACTION)
            self.assertEqual(action_params["custom_action_param"], slot)
            box = handler.analyze(context, SimpleNamespace(
                node_name="frame", custom_recognition_param=str(slot), image="native-frame"))
            if box is not None:
                action_handler.run(context, SimpleNamespace(node_name="action", custom_action_param=str(slot)))
            return box

        context.run_task.side_effect = run_task
        overrides = {"frame": {"post_delay": 500}}
        self.assertEqual(ui_flow.run_observed_task(
            context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides), [10, 20, 30, 40])
        observe.assert_called_once_with(context, "native-frame")
        action.assert_called_once_with(context)
        action.side_effect = RuntimeError("action failed")
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            ui_flow.run_observed_task(
                context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides)
        observe.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            ui_flow.run_observed_task(
                context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides)
        self.assertTrue(all(slot not in ui_flow._invocations for slot in slots))


if __name__ == "__main__":
    unittest.main()
