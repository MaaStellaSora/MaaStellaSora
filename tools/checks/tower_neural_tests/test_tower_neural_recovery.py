"""Archive completed journals and retry a failed archive on the next task."""
import json
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import Mock, patch

from tower_temp_directory import TowerTempDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import research_store, sampling_data
from custom.climb_tower_neural.research_data import export_payload


class TowerNeuralRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = TowerTempDirectory()
        self.addCleanup(temporary.cleanup)
        self.app_dir = Path(temporary.name)
        self.first = sampling_data.SamplingCollector(self.app_dir, Mock())
        self.second = sampling_data.SamplingCollector(self.app_dir, Mock())
        self.first.begin_task("cn", "test")
        self.run_id = self.first.start_intent("start")
        self.first.confirm_start("entered")
        self.wallet_id = self.first.emit("wallet_observed", coin=410, coin_complete=True)
        self.directory = self.first.directory
        self.marker = self.directory / "queue" / f"{self.run_id}.open.json"
        self.run_path = self.directory / "runs" / f"{self.run_id}.jsonl"
        self.database = self.first.research_store.database_path
        (self.app_dir / "recycled").mkdir()
        recycling = patch.object(research_store, "recycle_file", side_effect=self.recycle)
        recycling.start()
        self.addCleanup(recycling.stop)

    def recycle(self, path):
        # Real file moves keep temporary fixtures out of the Windows Recycle Bin.
        path = Path(path)
        if path.exists():
            path.rename(self.app_dir / "recycled" / path.name)

    def test_observations_stay_in_journal_until_the_completed_run_is_archived(self):
        inventory = self.first.emit("note_inventory_observed", counts={"alpha": 5},
                                    complete=True, scope_melodies=["alpha"])
        menu = self.first.emit("event_menu_observed", question=None, choices=[], ocr_missing=["question"])
        self.assertFalse(self.database.exists())
        self.assertIsNone(self.first.research_store.run_status(self.run_id))
        self.assertTrue(self.run_path.exists())
        self.first.finish_run("settlement_saved", completion_observed=True)
        tables = export_payload(self.database, self.run_id)["tables"]
        records = {row["record_id"]: json.loads(row["payload_json"]) for row in tables["records"]}
        self.assertEqual(records[self.wallet_id]["coin"], 410)
        self.assertEqual(records[inventory]["counts"], {"alpha": 5})
        self.assertEqual(records[menu]["ocr_missing"], ["question"])
        self.assertTrue(any(row["record_id"] == menu and row["code"] == "missing_observation"
                            for row in tables["quality_issues"]))
        self.assertEqual(tables["runs"][0]["lifecycle_status"], "completed")
        self.assertFalse(self.run_path.exists())

    def test_next_task_retries_its_own_closed_run_while_process_is_alive(self):
        with patch.object(self.first.research_store, "checkpoint", side_effect=sqlite3.OperationalError("busy")):
            self.first.finish_run("settlement_saved", completion_observed=True)
        self.assertIsNone(self.first.research_store.run_status(self.run_id))
        self.second.recover_interrupted()
        self.assertTrue(self.marker.exists())
        self.first.begin_task("cn", "next")
        tables = export_payload(self.database, self.run_id)["tables"]
        self.assertEqual(tables["runs"][0]["lifecycle_status"], "completed")
        self.assertEqual([json.loads(row["payload_json"])["coin"] for row in tables["records"]
                          if row["record_id"] == self.wallet_id], [410])
        self.assertFalse(self.marker.exists())


if __name__ == "__main__":
    unittest.main()
