PRAGMA foreign_keys = ON;
PRAGMA user_version = 2;

CREATE TABLE IF NOT EXISTS presets (
    preset_key TEXT PRIMARY KEY,
    target_vector_json TEXT NOT NULL, target_vector_complete INTEGER NOT NULL,
    content_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, physical_game_id TEXT NOT NULL,
    segment_index INTEGER NOT NULL, segment_count INTEGER NOT NULL,
    preset_key TEXT REFERENCES presets(preset_key), language TEXT,
    lifecycle_status TEXT NOT NULL CHECK(lifecycle_status IN ('completed','interrupted','open')),
    termination_reason TEXT, termination_basis TEXT NOT NULL,
    full_run_start_observed INTEGER NOT NULL, completion_observed INTEGER NOT NULL,
    quality_status TEXT NOT NULL CHECK(quality_status IN ('valid','partial','suspect','invalid'))
);
CREATE INDEX IF NOT EXISTS runs_preset ON runs(preset_key);
CREATE INDEX IF NOT EXISTS runs_physical_game ON runs(physical_game_id);
CREATE TABLE IF NOT EXISTS records (
    record_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), sequence INTEGER,
    event_type TEXT NOT NULL, basis TEXT NOT NULL,
    quality_status TEXT NOT NULL CHECK(quality_status IN ('valid','partial','suspect','invalid')),
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS records_timeline ON records(run_id,sequence);
CREATE INDEX IF NOT EXISTS records_event ON records(event_type,run_id);
CREATE TABLE IF NOT EXISTS quality_issues (
    issue_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
    record_id TEXT REFERENCES records(record_id), field_path TEXT NOT NULL, code TEXT NOT NULL,
    severity TEXT NOT NULL CHECK(severity IN ('partial','suspect','invalid')),
    evidence_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS issues_location ON quality_issues(run_id,record_id,field_path);
CREATE INDEX IF NOT EXISTS issues_record ON quality_issues(record_id);
