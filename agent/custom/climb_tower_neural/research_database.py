"""Commit and load projected research tables in SQLite transactions."""
from contextlib import closing
from pathlib import Path
import sqlite3

from .research_tables import FORMAT, SCHEMA_VERSION, TABLES


DATABASE_FILE = "research.sqlite3"


def insert_compact_payload(database_path, payload):
    """Idempotently store rows projected by the journal builder."""
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection, connection:
        # Replace a checkpoint and its quality together in one commit.
        connection.executescript("PRAGMA foreign_keys=ON;\nBEGIN;\n" +
            Path(__file__).with_name("research_schema.sql").read_text(encoding="utf-8"))
        for run in payload["tables"]["runs"]:
            connection.execute("DELETE FROM quality_issues WHERE run_id=?", (run["run_id"],))
            connection.execute("DELETE FROM records WHERE run_id=?", (run["run_id"],))
        for table in TABLES:
            rows = payload["tables"].get(table, [])
            if not rows:
                continue
            columns = tuple(rows[0])
            names = ",".join('"' + column + '"' for column in columns)
            values = ",".join("?" for _ in columns)
            primary = [column[1] for column in connection.execute(f'PRAGMA table_info("{table}")') if column[5]]
            target = ",".join('"' + column + '"' for column in primary)
            updates = ",".join(f'"{column}"=excluded."{column}"' for column in columns if column not in primary)
            action = "DO UPDATE SET " + updates if updates else "DO NOTHING"
            # Updating in place avoids deleting a parent referenced by existing
            # rows when the same run is checkpointed again.
            connection.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({values}) ON CONFLICT({target}) {action}',
                                   ([row[column] for column in columns] for row in rows))
        connection.execute("DELETE FROM presets WHERE NOT EXISTS (SELECT 1 FROM runs r WHERE r.preset_key=presets.preset_key)")


def export_payload(database_path, run_id):
    """Read one run and its referenced normalized rows, without collector logs."""
    database_path = Path(database_path).resolve()
    with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        if not connection.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
            raise ValueError(f"Unknown state-space run: {run_id}")
        queries = {
            "presets": "SELECT p.* FROM presets p JOIN runs r USING(preset_key) WHERE r.run_id=? ORDER BY p.preset_key",
            "runs": "SELECT * FROM runs WHERE run_id=?",
            "records": "SELECT * FROM records WHERE run_id=? ORDER BY sequence,record_id",
            "quality_issues": "SELECT * FROM quality_issues WHERE run_id=? ORDER BY issue_id",
        }
        tables = {table: [dict(row) for row in connection.execute(queries[table], (run_id,))]
                  for table in TABLES}
    return dict(format=FORMAT, schema_version=SCHEMA_VERSION, tables=tables)
