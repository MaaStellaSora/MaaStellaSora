"""Project normalized research data into compact database rows."""
import hashlib
import json

from .research_compaction import compact_evidence, compact_preset, compact_record
from .research_quality import QUALITY_RANK


SCHEMA_VERSION = 2
FORMAT = "maa-state-space-database"
TABLES = ("presets", "runs", "records", "quality_issues")


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_key(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def project_tables(run, original_preset, vector, records, quality):
    run_id = run["run_id"]
    content = compact_preset(original_preset)
    preset_key = stable_key([content, vector])
    preset = dict(preset_key=preset_key, target_vector_json=canonical_json(vector),
                  target_vector_complete=vector is not None, content_json=canonical_json(content))
    run_row = dict(run_id=run_id, physical_game_id=run_id, segment_index=1, segment_count=1,
        preset_key=preset_key, language=run["language"], lifecycle_status=run["lifecycle_status"],
        termination_reason=run["termination_reason"], termination_basis=run["termination_basis"],
        full_run_start_observed=run["full_run_start_observed"], completion_observed=run["completion_observed"],
        quality_status=max(quality.record_quality.values(), key=QUALITY_RANK.get, default="valid"))
    projected_records = []
    removed = {}
    for row in records:
        event = row["event_type"]
        rid = row["record_id"]
        data = compact_record(event, row["payload"])
        if data is None:
            removed[rid] = row
            continue
        projected_records.append(dict(record_id=rid, run_id=run_id, sequence=row["sequence"],
            event_type=event, basis=row["basis"], quality_status=quality.record_quality[rid],
            payload_json=canonical_json(data)))
    issues = {}
    for issue in quality.issues.values():
        evidence = compact_evidence(issue["evidence"])
        rid = issue["record_id"]
        if rid in removed:
            original = removed[rid]
            if original["event_type"] in {"model_decision", "policy_decision", "fallback_policy_decision", "context_run_task"}:
                continue
            evidence.setdefault("affected_from_sequence", original["sequence"])
            evidence.setdefault("affected_through_sequence", original["sequence"])
            rid = None
        identity = [run_id, rid, issue["field_path"], issue["code"], issue["severity"], evidence]
        key = stable_key(identity)
        issues[key] = dict(issue_id=key, run_id=run_id, record_id=rid, field_path=issue["field_path"],
            code=issue["code"], severity=issue["severity"], evidence_json=canonical_json(evidence))
    tables = dict(presets=[preset], runs=[run_row], records=projected_records,
                  quality_issues=[issues[key] for key in sorted(issues)])
    return dict(format=FORMAT, schema_version=SCHEMA_VERSION, tables=tables)
