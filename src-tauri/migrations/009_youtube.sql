-- YouTube channel publishing records.
--
-- Additive only. No existing clip, export, source, analysis or publication row
-- is rewritten. A YouTube upload is an additional ledger entry that points at
-- an existing `clip_exports` row; deleting a local file later never deletes
-- that export row, the clip timestamps, the transcript or the candidate.
--
-- No OAuth material lives here. The refresh token and the Google client secret
-- are stored in Windows Credential Manager under Bread/YouTube/*; this schema
-- only records the public channel identity and the upload's own state.

BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS youtube_account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    channel_id TEXT NOT NULL,
    channel_title TEXT NOT NULL,
    channel_handle TEXT,
    avatar_url TEXT,
    scopes TEXT NOT NULL DEFAULT '',
    connected_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    refreshed_at TEXT,
    disconnected_at TEXT
);

-- One row per rendered clip. `UNIQUE(export_id)` is the duplicate-upload guard:
-- a second upload of the same local file cannot create a second queue record.
CREATE TABLE IF NOT EXISTS youtube_uploads (
    id TEXT PRIMARY KEY,
    export_id TEXT NOT NULL UNIQUE REFERENCES clip_exports(id) ON DELETE CASCADE,
    source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER,
    channel_id TEXT,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    category_id TEXT NOT NULL DEFAULT '22',
    privacy TEXT NOT NULL DEFAULT 'unlisted' CHECK (privacy IN ('private','unlisted','public')),
    made_for_kids INTEGER CHECK (made_for_kids IN (0,1)),
    metadata_source TEXT NOT NULL DEFAULT 'local',
    state TEXT NOT NULL DEFAULT 'draft'
        CHECK (state IN ('draft','queued','preparing','uploading','uploaded','processing','succeeded','failed','cancelled')),
    stage TEXT NOT NULL DEFAULT 'draft',
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    upload_url TEXT,
    bytes_sent INTEGER NOT NULL DEFAULT 0 CHECK (bytes_sent >= 0),
    video_id TEXT,
    video_url TEXT,
    processing_status TEXT,
    processing_progress INTEGER,
    error_code TEXT,
    error_message TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    uploaded_at TEXT,
    processed_at TEXT,
    local_deleted_at TEXT,
    local_delete_verified INTEGER NOT NULL DEFAULT 0 CHECK (local_delete_verified IN (0,1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS youtube_uploads_state ON youtube_uploads(state, created_at DESC);
CREATE INDEX IF NOT EXISTS youtube_uploads_video ON youtube_uploads(video_id);

-- A removed local file is recorded on the rows that already describe it, so
-- history keeps working after the MP4 is gone.
ALTER TABLE clip_exports ADD COLUMN local_deleted_at TEXT;
ALTER TABLE sources ADD COLUMN local_deleted_at TEXT;

PRAGMA user_version = 9;
COMMIT;
