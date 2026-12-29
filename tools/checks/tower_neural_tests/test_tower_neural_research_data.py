"""Keep state-space observations and their quality when journals are compacted."""
from contextlib import closing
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
from custom.climb_tower.climb_tower_potential.context import Potential, PotentialLayouts
from custom.climb_tower_neural import research_data, research_database
from custom.climb_tower_neural.name_matching import NameMatch
from custom.climb_tower_neural.potential_reading import NAME_NODE
from custom.climb_tower_neural.provisional_cards import CardBinding
from custom.climb_tower_neural.purchase_evidence import purchase_wallet_evidence
from custom.climb_tower_neural.sampling_data import SamplingCollector
from custom.climb_tower_neural.sampling_evidence import ReadEvidence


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
        research_database.insert_compact_payload(self.database, payload)
        return research_database.export_payload(self.database, "run-1")

    def payloads(self, payload):
        return {row["record_id"]: json.loads(row["payload_json"])
                for row in payload["tables"]["records"]}

    def query(self, sql):
        with closing(sqlite3.connect(self.database)) as connection:
            views = Path(__file__).with_name("fixtures") / "research_views.sql"
            connection.executescript(views.read_text(encoding="utf-8"))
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

    def test_interrupted_combined_interval_is_partial_not_suspect(self):
        sources = [dict(source_type="event", operation_id="event-9"), dict(source_type="battle", operation_id="battle-10")]
        payload = self.project(("cut", "note_delta", note_delta(operation_id="combined", source_type="combined_interval",
            floor=None, floor_complete=False, complete=False, total=None, reason="task_end", mixed_sources=sources,
            interval_basis="event_then_battle_without_intermediate_capture", independently_observed=False,
            analysis_eligible=False, probability_eligible=False, analysis_exclusion_reason="combined_sources_not_separable")))
        self.assertEqual({row["severity"] for row in payload["tables"]["quality_issues"] if row["record_id"] == "cut"}, {"partial"})

    def test_only_input_gap_evidence_survives_decision_compaction(self):
        input_gap = dict(model_id="joint", concerto_weight=2,
                        input_issues=["note_inventory_incomplete"], decision_index=2,
                        action_record={"kind": "SELECT", "index": 1})
        records = self.payloads(self.project(
            ("joint", "model_decision", dict(joint_replay={}, values=[])),
            ("input_gap", "model_decision", dict(input_gap, joint_replay={}, values=[])),
        ))
        self.assertNotIn("joint", records)
        self.assertEqual(records["input_gap"], input_gap)

    def test_run_id_logged_once_on_confirmed_recording_start(self):
        for recording in (True, False):
            with self.subTest(recording=recording):
                collector = SamplingCollector(self.directory, Mock())
                collector.begin_task("cn", recording=recording)
                collector.logger.debug.reset_mock()
                run_id = collector.start_intent("start", collector.session.prepare_run())
                collector.logger.debug.assert_not_called()
                self.assertEqual(collector.confirm_start("entered"), recording)
                self.assertFalse(collector.confirm_start("entered"))
                if recording:
                    collector.logger.debug.assert_called_once_with("Tower game recording run %s", run_id)
                else:
                    collector.logger.debug.assert_not_called()

    def test_purchase_receipt_stays_authoritative_when_archived_wallets_disagree(self):
        before = dict(observation_id="before", coin=1216, coin_complete=True)
        after = dict(observation_id="after", operation_id="buy", coin=1171, coin_complete=True)
        receipt = purchase_wallet_evidence("buy", 45, [after], before_wallet=before, pipeline_wallet=after)
        attempt = dict(operation_id="buy", wallet_before_observation_id="before")
        result = dict(operation_id="buy", item={"price": 45}, success=True, reward_committed=True)
        for after_rows, evidence, issue_code in (
            ([], receipt, "purchase_archive_wallet_missing"),
            ([("after", "wallet_observed", dict(after, coin=1151))], receipt, "purchase_archive_wallet_conflict"),
            ([("after", "wallet_observed", after)], {}, None),
        ):
            with self.subTest(issue_code=issue_code):
                payload = self.project(
                    ("before", "wallet_observed", before),
                    ("attempt", "purchase_attempt", attempt),
                    *after_rows,
                    ("later", "wallet_observed", dict(after, observation_id="later", coin=1151)),
                    ("result", "purchase_result", dict(result, **evidence)),
                )
                stored = self.payloads(payload)["result"]
                self.assertEqual((stored["coins_before"], stored["coins_after"], stored["purchase_debit"]), (1216, 1171, 45))
                self.assertIs(stored["operation_confirmed"], True)
                self.assertEqual(stored["wallet_observation_id"], "after")
                self.assertEqual(stored["pipeline_wallet_observation_id"], "after" if evidence else "later")
                issues = [row["code"] for row in payload["tables"]["quality_issues"] if row["record_id"] == "result"]
                self.assertEqual(issues, [issue_code] if issue_code else [])

    def test_title_evidence_stays_ambiguous_when_the_page_settled_the_card(self):
        known = dict(potential_id=101, role=1, character_id=42, name_zh_cn="共有名称", rarity_class="rare", target_level=3)
        other = dict(known, potential_id=102)
        preset = dict(language="cn", pools=[[3, 0]], party=[dict(role=1, character_id=42, targets=[known, other])])
        potential = Potential(PotentialLayouts()[3][0], index=0, rarity="rare", name="共有名称",
                              old_level=0, new_level=1, selected=True)
        for matches in ((known,), (known, other)):
            with self.subTest(matches=len(matches)):
                binding = CardBinding((known,), catalogue_match=NameMatch(matches, "normalized_name", 1.))
                params = SimpleNamespace(potential_source="default", selected_potential_offset=35)
                page = SimpleNamespace(params=params, potentials=[potential],
                                       bindings=(binding,), core_potential=False, level_upped=False, refresh_count=0,
                                       reward_source="unknown", current_coin=200, refresh_cost=10)
                collector = SamplingCollector(self.directory / str(len(matches)), Mock())
                collector.begin_task("cn")
                collector.start_intent("start", collector.session.prepare_run())
                collector.confirm_start("entered")
                collector.bind_preset(preset)
                read = ReadEvidence("potential_page", links=collector.prepare_offer(page))
                hits = [dict(text=potential.name, score=.97)]
                x, y, w, h = potential.general_potential_name_roi
                read.recognitions.append(dict(node_name=NAME_NODE, roi=[x, y - 35, w, h],
                    raw_result=dict(hit=True, filtered_results=hits, all_results=hits)))
                with patch.object(collector, "emit", wraps=collector.emit) as emit:
                    collector.observe_offer(page, read)
                observed, = (call.kwargs["candidates"][0] for call in emit.call_args_list
                             if call.args == ("offer_observed",))
                confirmed = len(matches) == 1
                self.assertEqual(observed["id_candidates"], [101] if confirmed else [101, 102])
                self.assertEqual(observed["potential_id"], 101 if confirmed else None)
                self.assertEqual(observed["character_id"], 42 if confirmed else None)
                self.assertEqual((observed["role"], observed["recognition_errors"]),
                                 (1, [] if confirmed else ["unresolved_identity"]))


if __name__ == "__main__":
    unittest.main()
