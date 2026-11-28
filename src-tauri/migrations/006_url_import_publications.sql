-- URL acquisition provenance and the publication ledger.
--
-- Additive only: no existing column, row or table is rewritten, and no user
-- data is removed. A downloaded recording is still an ordinary `sources` row;
-- `source_downloads` only records where it came from.
--
-- Publications record what Bread asked Postiz to publish and what Postiz last
-- reported. They never contain an API key: the key lives in Windows Credential
-- Manager under Bread/Postiz.

BEGIN IMMEDIATE;

ALTER TABLE candidates ADD COLUMN boundary_source TEXT;

CREATE TABLE IF NOT EXISTS source_downloads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL UNIQUE REFERENCES sources(id) ON DELETE CASCADE,
    canonical_url TEXT NOT NULL UNIQUE,
    webpage_url TEXT,
    title TEXT,
    uploader TEXT,
    extractor TEXT,
    format_id TEXT,
    height INTEGER,
    downloaded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS publications (
    id TEXT PRIMARY KEY,
    export_id TEXT NOT NULL REFERENCES clip_exports(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    channel_name TEXT,
    mode TEXT NOT NULL,
    scheduled_for TEXT,
    post_id TEXT,
    group_id TEXT,
    status TEXT NOT NULL,
    release_url TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS publications_export ON publications(export_id, created_at DESC);

PRAGMA user_version = 6;
COMMIT;
