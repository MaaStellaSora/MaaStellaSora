"""Keep state-space observations and their quality when journals are compacted."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import unittest

from tower_temp_directory import TowerTempDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
from custom.climb_tower_neural import research_data


def candidate(**overrides):
    value = dict(slot=0, role=1, potential_id=101, character_id=1,
                 canonical_rarity="rare", level_before=0, offered_level_after=1,
                 level_delta=1, target_level=3, recognition_status="ok")
    value.update(overrides)
    return value


def offer(**overrides):
    value = dict(offer_id="offer-1", reward_chain_id="reward-1", source="battle",
                 source_type="battle", floor=1, floor_complete=True,
                 same_page_read_index=1, candidate_read_complete=True,
                 candidates_complete=True, recognition_consistent=True,
                 candidates=[candidate()], owned=[], owned_complete=True)
    value.update(overrides)
    return value


def note_delta(**overrides):
    value = dict(operation_id="battle-1", source_type="battle", floor=1,
                 floor_complete=True, before={"alpha": 0}, after={"alpha": 2},
                 delta={"alpha": 2}, total=2, complete=True,
                 scope_melodies=["alpha"], tracked_melodies=["alpha"],
                 independently_observed=True, analysis_eligible=True,
                 probability_eligible=True)
    value.update(overrides)
    return value


class TowerNeuralResearchDataTests(unittest.TestCase):
    def setUp(self):
        temporary = TowerTempDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.database = self.directory / "research.sqlite3"

    def project(self, *events):
        preset = dict(party=[dict(role=1, character_id=1, targets=[dict(
            potential_id=101, rarity_class="rare", target_level=3)])])
        events = (("start", "exploration_start", dict(
            original_preset=preset, full_run_start_observed=True, owned=[], owned_complete=True)),
            *events, ("end", "exploration_end", dict(
                reason="settlement_saved", completion_observed=True)))
        rows = [dict(schema_version=3, collector_version="test", event_type=event,
            record_type=event, record_id=record_id, run_id="run-1", session_id="session-1",
            task_id="task-1", participant_id="private-participant",
            sequence=sequence, run_sequence=sequence,
            timestamp=f"2026-11-14T00:00:{sequence:02d}+09:00", lang_type="cn",
            target_vector=[3], target_vector_complete=True, **fields)
            for sequence, (record_id, event, fields) in enumerate(events, 1)]
        path = self.directory / "runs/run-1.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        payload = research_data.build_payload(path)
        research_data.import_payload(self.database, payload)
        return research_data.export_payload(self.database, "run-1")

    def payloads(self, payload):
        return {row["record_id"]: json.loads(row["payload_json"])
                for row in payload["tables"]["records"]}

    def query(self, sql):
        with closing(sqlite3.connect(self.database)) as connection:
            return connection.execute(sql).fetchall()

    def test_ambiguous_candidates_and_quality_ranges_survive_compaction(self):
        payload = self.project(
            ("prefix", "note_delta", note_delta(operation_id="battle-before-event", floor=None,
                floor_complete=False, probability_eligible=False)),
            ("route", "note_source_floor_confirmed", dict(operation_id="battle-before-event",
                source_type="battle", floor=14, floor_source="confirmed_battle_route")),
            ("attempt", "selection_result_attempt", dict(operation_id="unconfirmed-selection")),
            ("offer", "offer_observed", offer(candidates=[candidate(potential_id=None,
                name="ambiguous name", id_candidates=[101, 102], recognition_status="conflict",
                parsed_values=[1, 2], conflicts=[1, 2])])),
            ("after", "note_delta", note_delta(operation_id="battle-4", floor=4)),
        )
        records = self.payloads(payload)
        self.assertEqual((records["prefix"]["floor"], records["prefix"]["floor_source"]),
                         (14, "confirmed_battle_route"))
        ambiguous, = records["offer"]["candidates"]
        self.assertEqual(ambiguous["id_candidates"], [101, 102])
        self.assertEqual(ambiguous["parsed_values"], [1, 2])
        self.assertEqual(ambiguous["conflicts"], [1, 2])
        self.assertEqual(ambiguous["name"], "ambiguous name")
        issue, = (row for row in payload["tables"]["quality_issues"]
                  if row["code"] == "unconfirmed_action_tail")
        self.assertEqual(issue["severity"], "partial")
        self.assertEqual(json.loads(issue["evidence_json"])["operation_id"], "unconfirmed-selection")
        self.assertEqual(self.query("SELECT record_id,quality_status,usable_for_interval_statistics "
                                    "FROM note_deltas ORDER BY sequence"),
                         [("prefix", "valid", 1), ("after", "partial", 0)])
        self.assertEqual(self.query("SELECT quality_status,usable_for_draw_statistics FROM potential_draw_validity"),
                         [("suspect", 0)])


if __name__ == "__main__":
    unittest.main()
