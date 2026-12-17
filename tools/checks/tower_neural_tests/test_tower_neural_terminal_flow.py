"""Settlement navigation stays in Pipeline; listeners only record."""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_tower_neural_wallet_state import tracker_at_quiz  # imports Agent fixtures
from custom.climb_tower_neural import interactor, sampling_events, settlement_reader
from custom.climb_tower_neural.maa_hook import ValueModelRuntime


class TowerNeuralTerminalFlowTests(unittest.TestCase):
    def test_result_prompt_excludes_dialogue_and_yields_to_the_calling_pipeline(self):
        assets = Path(__file__).resolve().parents[3] / "assets"
        task = json.loads((assets / "interface/tasks/climb_tower_neural.json").read_text(encoding="utf-8"))
        close = "星塔_点击空白处关闭_agent"
        entry = task["task"][0]["pipeline_override"][close]
        prompt, = entry["recognition"]["param"]["all_of"]
        for region, label, dialogue in (("base", "点击空白处继续", "接下来的路也请继续"),
                                        ("jp", "タップして続ける", "深夜まで仕事を続けること！")):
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
        jp_bag = json.loads((root / "assets/resource/jp/pipeline/climb_tower/climb_tower_agent_sub_bag.json")
                            .read_text(encoding="utf-8"))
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
        jp_context = Mock()
        jp_context.get_node_data.side_effect = jp_bag.__getitem__
        settlement_reader.configure_settlement_tab(jp_context)
        jp_context.override_pipeline.assert_called_once_with({
            switch: {"recognition": {"param": {"expected": ["ロスレコスキル"]}}},
        })
        runtime = SimpleNamespace(session=SimpleNamespace(run_confirmed=True), note_decisions=Mock())
        context = Mock(tasker=SimpleNamespace(stopping=False))
        with patch.object(settlement_reader.Interactor, "capture", return_value="frame"):
            self.assertTrue(settlement_reader.SettlementNotes(runtime).run(context, None))
        runtime.note_decisions.settlement.assert_called_once_with(context, "frame")
        context.run_task.assert_not_called()
        context.override_pipeline.assert_not_called()

    def test_listeners_do_not_commit_event_and_stop_keeps_framework_status(self):
        collector = Mock(enabled=True, session=SimpleNamespace(run_confirmed=True), upload=None)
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
        collector.emit.assert_called_once_with("task_end", status="stopped", framework_status="succeeded")
        collector.finish_at_boundary.assert_called_once_with("task_ended_without_settlement",
            task_status={"status": "stopped", "framework_status": "succeeded"})
        runtime.notes.finish.assert_called_once_with("task_end", final=True)
        collector.finish_at_boundary.reset_mock()
        runtime.notes.finish.reset_mock()
        runtime.task_open = True
        sink.task_id = 8
        sink.on_raw_notification(SimpleNamespace(stopping=False), "Tasker.Task.Succeeded", {"task_id": 8})
        runtime.notes.finish.assert_called_once_with("task_restart", final=True)
        collector.finish_at_boundary.assert_not_called()

    def test_pipeline_bridge_shares_one_slot_and_releases_it_on_error(self):
        context = Mock(tasker=SimpleNamespace(stopping=False))
        handler = interactor.FrameObservation()
        action_handler = interactor.PipelineAction()
        observe = Mock(return_value=[10, 20, 30, 40])
        action = Mock(return_value=True)
        slots = []

        def run_task(entry, overrides):
            self.assertEqual(entry, "entry")
            self.assertEqual(overrides["frame"]["post_delay"], 500)
            params = overrides["frame"]["recognition"]["param"]
            self.assertEqual(params["custom_recognition"], interactor.FRAME_RECOGNITION)
            slot = params["custom_recognition_param"]
            slots.append(slot)
            action_params = overrides["action"]["action"]["param"]
            self.assertEqual(action_params["custom_action"], interactor.PIPELINE_ACTION)
            self.assertEqual(action_params["custom_action_param"], slot)
            box = handler.analyze(context, SimpleNamespace(
                node_name="frame", custom_recognition_param=str(slot), image="native-frame"))
            if box is not None:
                action_handler.run(context, SimpleNamespace(node_name="action", custom_action_param=str(slot)))
            return box

        context.run_task.side_effect = run_task
        overrides = {"frame": {"post_delay": 500}}
        self.assertEqual(interactor.Interactor.run_observed_task(
            context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides), [10, 20, 30, 40])
        observe.assert_called_once_with(context, "native-frame")
        action.assert_called_once_with(context)
        action.side_effect = RuntimeError("action failed")
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            interactor.Interactor.run_observed_task(
                context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides)
        observe.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            interactor.Interactor.run_observed_task(
                context, "entry", {"frame": observe}, actions={"action": action}, overrides=overrides)
        self.assertTrue(all(slot not in interactor._operations for slot in slots))


if __name__ == "__main__":
    unittest.main()
