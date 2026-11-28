-- Automatic URL → clips pipeline records.
--
-- Additive only. One row describes one "Get clips" run: its link, the resolved
-- title, the source and analysis it points at, the export batch and the folder
-- the finished MP4 files were written to. Clip-level rows keep living in
-- `clip_exports`, so a failed clip can be retried without this table changing.

BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS auto_jobs (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    canonical_url TEXT,
    title TEXT,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    error_message TEXT,
    source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    analysis_job_id TEXT,
    export_batch_id TEXT,
    output_dir TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS auto_jobs_created ON auto_jobs(created_at DESC);

PRAGMA user_version = 8;
COMMIT;
