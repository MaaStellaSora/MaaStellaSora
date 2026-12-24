"""Archive completed journals and retry a failed archive on the next task."""
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tower_temp_directory import TowerTempDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import research_store, sampling_data, sampling_events, sampling_journal
from custom.climb_tower_neural.maa_hook import ValueModelRuntime
from custom.climb_tower_neural.research_database import export_payload


class TowerNeuralRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = TowerTempDirectory()
        self.addCleanup(temporary.cleanup)
        self.app_dir = Path(temporary.name)
        self.second = sampling_data.SamplingCollector(self.app_dir, Mock())
        (self.app_dir / "interface.json").write_text('{"version":"v1.10.0"}', encoding="utf-8")
        (self.app_dir / "recycled").mkdir()
        recycling = patch.object(research_store, "recycle_file", side_effect=self.recycle)
        recycling.start()
        self.addCleanup(recycling.stop)
        self.start_run()

    def start_run(self):
        self.first = sampling_data.SamplingCollector(self.app_dir, Mock())
        self.first.begin_task("cn", concerto_weight=1.5, model_id="compact")
        self.run_id = self.first.start_intent("start", self.first.session.prepare_run())
        self.first.session.begin_run()
        self.first.confirm_start("entered")
        self.wallet_id = self.first.emit("wallet_observed", coin=410, coin_complete=True)
        self.directory = self.first.directory
        self.marker = self.directory / "queue" / f"{self.run_id}.open.json"
        self.run_path = self.directory / "runs" / f"{self.run_id}.jsonl"
        self.database = self.first.research_store.database_path
        runtime = ValueModelRuntime.__new__(ValueModelRuntime)
        runtime.collector, runtime.session = self.first, self.first.session
        runtime.notes, runtime.joint, runtime.logger = Mock(), Mock(), Mock()
        runtime.tracker = runtime.confirmed_preset = None
        runtime.task_open = True
        self.runtime = runtime

    def task_end(self, message, reason):
        sink = sampling_events.TowerTaskSink(self.runtime)
        sink.task_id = 7
        # A terminal notification is self-contained. No tasker RPC may dispatch the next task here.
        sink.on_raw_notification(None, message, {"task_id": 7, "reason": reason})

    def archived_end(self):
        tables = export_payload(self.database, self.run_id)["tables"]
        end, = (json.loads(row["payload_json"]) for row in tables["records"] if row["event_type"] == "exploration_end")
        return tables, end

    def recycle(self, path):
        # Real file moves keep temporary fixtures out of the Windows Recycle Bin.
        path = Path(path)
        if path.exists():
            path.rename(self.app_dir / "recycled" / path.name)

    def test_recovery_keeps_observations_when_the_process_ends_after_saving(self):
        bar = dict(bar_evidence={"observed_order": ["alpha"]}, bar_reason="clear_ordered_inventory_row")
        inventory = self.first.emit("note_inventory_observed", counts={"alpha": 5}, observation=bar,
                                    complete=True, scope_melodies=["alpha"])
        setup = self.first.emit("note_bag_setup_observed", inventory=dict(bar_observation=bar))
        menu = self.first.emit("event_menu_observed", question=None, choices=[], ocr_missing=["question"])
        self.assertFalse(self.database.exists())
        self.assertIsNone(self.first.research_store.run_status(self.run_id))
        self.assertTrue(self.run_path.exists())
        sink = sampling_events.TowerContextSink(self.first)
        save_node = "星塔_神经网络_结算保存"
        sink.on_raw_notification(None, "Node.PipelineNode.Succeeded", {
            "name": "星塔_神经网络_商店_点击上楼",
            "node_details": {"name": "星塔_神经网络_商店_普通离店已确认"},
        })
        sink.on_raw_notification(None, "Node.Action.Failed", {"name": save_node})
        self.assertFalse(self.first.settlement_seen)
        sink.on_raw_notification(None, "Node.Action.Succeeded", {"name": save_node})
        self.assertTrue(self.first.settlement_seen)
        sink.on_raw_notification(None, "Node.PipelineNode.Succeeded", {
            "name": "星塔_神经网络_结算秘纹验收", "node_details": {"name": save_node},
        })
        with patch.object(research_store, "process_alive", return_value=False):
            self.second.recover_interrupted()
        tables = export_payload(self.database, self.run_id)["tables"]
        records = {row["record_id"]: json.loads(row["payload_json"]) for row in tables["records"]}
        start = next(records[row["record_id"]] for row in tables["records"] if row["event_type"] == "exploration_start")
        self.assertEqual((start["model_id"], start["maa_version"], start["concerto_weight"]),
                         ("compact", "v1.10.0", 1.5))
        self.assertEqual(records[self.wallet_id]["coin"], 410)
        self.assertEqual(records[inventory]["counts"], {"alpha": 5})
        self.assertEqual(records[inventory]["observation"], {"bar_reason": bar["bar_reason"]})
        self.assertEqual(records[setup]["inventory"]["bar_observation"], records[inventory]["observation"])
        self.assertIn("bar_evidence", bar)
        self.assertEqual(records[menu]["ocr_missing"], ["question"])
        self.assertTrue(any(row["record_id"] == menu and row["code"] == "missing_observation"
                            for row in tables["quality_issues"]))
        self.assertEqual([records[row["record_id"]]["lifecycle_type"]
                          for row in tables["records"] if row["event_type"] == "lifecycle_observed"],
                         ["shop_leave", "settlement_save"])
        self.assertEqual(tables["runs"][0]["lifecycle_status"], "completed")
        self.assertEqual(tables["runs"][0]["termination_basis"], "local_log_recovery")
        self.assertFalse(self.run_path.exists())

    def test_next_task_retries_its_own_closed_run_while_process_is_alive(self):
        sampling_events.TowerContextSink(self.first).on_raw_notification(None,
            "Node.Action.Succeeded", {"name": "星塔_神经网络_结算保存"})
        with patch.object(self.first.research_store, "checkpoint", side_effect=sqlite3.OperationalError("busy")):
            self.task_end("Tasker.Task.Succeeded", "completed")
        self.assertIsNone(self.first.research_store.run_status(self.run_id))
        self.second.recover_interrupted()
        self.assertTrue(self.marker.exists())
        self.first.begin_task("cn")
        tables, end = self.archived_end()
        self.assertEqual(tables["runs"][0]["lifecycle_status"], "completed")
        self.assertEqual(end["task_status"], {"status": "succeeded", "framework_status": "succeeded"})
        self.assertEqual([json.loads(row["payload_json"])["coin"] for row in tables["records"]
                          if row["record_id"] == self.wallet_id], [410])
        self.assertFalse(self.marker.exists())

    def test_recovers_a_durable_closed_marker_after_terminal_append_failure(self):
        append_record, write_json = sampling_journal.append_record, sampling_journal.write_json
        ended_at = "2026-12-08T13:27:09.123+09:00"
        for recovery in ("owner", "dead_writer", "failed_marker"):
            with self.subTest(recovery=recovery):
                if recovery != "owner":
                    self.start_run()
                recovered_save = recovery == "owner"

                def append(path, data):
                    record = json.loads(data)
                    if record["event_type"] == "exploration_end" or record.get("lifecycle_type") == "settlement_save":
                        raise OSError("journal unavailable")
                    return append_record(path, data)

                def write(path, manifest):
                    if recovery == "failed_marker" and manifest.get("ended_at"):
                        raise OSError("finished marker unavailable")
                    return write_json(path, manifest)

                with patch.object(sampling_journal, "append_record", side_effect=append), \
                        patch.object(sampling_journal, "write_json", side_effect=write), \
                        patch.object(sampling_data, "timestamp", return_value=ended_at):
                    if recovered_save:
                        sampling_events.TowerContextSink(self.first).on_raw_notification(None,
                            "Node.Action.Succeeded", {"name": "星塔_神经网络_结算保存"})
                    self.task_end("Tasker.Task.Failed", "cancelled")

                marker = json.loads(self.marker.read_text(encoding="utf-8"))
                self.assertIsNone(self.first.research_store.run_status(self.run_id))
                self.second.recover_interrupted()
                self.assertIsNone(self.first.research_store.run_status(self.run_id))
                if recovery == "failed_marker":
                    self.assertNotIn("ended_at", marker)
                    self.first.research_store.retry_closed_runs()
                    self.assertIsNone(self.first.research_store.run_status(self.run_id))
                else:
                    self.assertEqual(marker["ended_at"], ended_at)
                    self.assertEqual(marker["task_status"], {"status": "stopped", "framework_status": "failed"})

                if recovery == "owner":
                    with patch.object(self.first.research_store, "checkpoint", side_effect=sqlite3.OperationalError("busy")):
                        self.first.research_store.retry_closed_runs()
                    self.assertTrue(self.marker.exists())
                    self.assertIsNone(self.first.research_store.run_status(self.run_id))
                    self.first.begin_task("cn")
                else:
                    with patch.object(research_store, "process_alive", return_value=False):
                        self.second.recover_interrupted()

                tables, end = self.archived_end()
                expected_reason = ("settlement_saved" if recovered_save else "process_ended_without_settlement"
                                   if recovery == "failed_marker" else "task_ended_without_settlement")
                self.assertEqual(tables["runs"][0]["termination_reason"], expected_reason)
                self.assertEqual(tables["runs"][0]["termination_basis"], "local_log_recovery")
                self.assertEqual(tables["runs"][0]["completion_observed"], int(recovered_save))
                self.assertTrue(any(issue["code"] == "journal_record_missing" for issue in tables["quality_issues"]))
                self.assertFalse(self.marker.exists())
                if recovery != "failed_marker":
                    self.assertEqual(end["task_status"], marker["task_status"])
                    saved_journal = self.app_dir / "recycled" / self.run_path.name
                    terminal = json.loads(saved_journal.read_text(encoding="utf-8").splitlines()[-1])
                    self.assertEqual(terminal["timestamp"], ended_at)
                else:
                    self.assertNotIn("task_status", end)

    def test_task_status_is_archived_without_changing_the_run_reason(self):
        for case, expected_status, reason in (
            ("manual", {"status": "stopped", "framework_status": "succeeded"}, "task_ended_without_settlement"),
            ("action_failed", {"status": "failed", "framework_status": "failed", "framework_reason": "action_failed"},
             "task_ended_without_settlement"),
            ("recognition_timeout", {"status": "failed", "framework_status": "failed",
                                     "framework_reason": "recognition_timeout"}, "task_ended_without_settlement"),
            ("save", {"status": "succeeded", "framework_status": "succeeded"}, "settlement_saved"),
            ("domain_stop", None, "potential_observation_incomplete"),
            ("restart", None, "next_task_started"),
        ):
            with self.subTest(case=case):
                if case != "manual":
                    self.start_run()
                if case == "save":
                    sampling_events.TowerContextSink(self.first).on_raw_notification(None,
                        "Node.Action.Succeeded", {"name": "星塔_神经网络_结算保存"})
                if case == "domain_stop":
                    context = SimpleNamespace(tasker=SimpleNamespace(post_stop=Mock()))
                    self.runtime.stop_model(context, reason, phase="potential", missing=("candidate",))
                    context.tasker.post_stop.assert_called_once()
                if case == "restart":
                    sampling_events.TowerTaskSink(self.runtime).on_raw_notification(
                        None, "Tasker.Task.Starting", {"task_id": 8})
                elif case in {"action_failed", "recognition_timeout"}:
                    self.task_end("Tasker.Task.Failed", case)
                elif case == "domain_stop":
                    self.task_end("Tasker.Task.Failed", "cancelled")
                else:
                    self.task_end("Tasker.Task.Succeeded", "cancelled" if case == "manual" else "completed")
                tables, end = self.archived_end()
                self.assertEqual(tables["runs"][0]["termination_reason"], reason)
                self.assertEqual(tables["runs"][0]["completion_observed"], int(case == "save"))
                self.assertEqual(end.get("task_status"), expected_status)
                if case != "restart":
                    session = self.app_dir / "recycled" / f"{self.first.session_id}.jsonl"
                    last = json.loads(session.read_text(encoding="utf-8").splitlines()[-1])
                    self.assertEqual(last["event_type"], "task_end")
                    self.assertEqual(last["status"], (expected_status or {"status": "stopped"})["status"])


if __name__ == "__main__":
    unittest.main()
