-- ClipsAI analysis provenance.
--
-- Additive only. Existing analysis rows keep every clip and source; they are
-- marked as produced by the removed Bread detector instead of being silently
-- reinterpreted as ClipsAI output.

BEGIN IMMEDIATE;

ALTER TABLE jobs ADD COLUMN analysis_engine TEXT NOT NULL DEFAULT 'bread-legacy';
ALTER TABLE jobs ADD COLUMN analysis_model TEXT;
ALTER TABLE jobs ADD COLUMN segmentation_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE jobs ADD COLUMN analysis_meta_json TEXT NOT NULL DEFAULT '{}';

ALTER TABLE candidates ADD COLUMN segment_text TEXT;
ALTER TABLE candidates ADD COLUMN sentence_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE candidates ADD COLUMN speech_coverage REAL;

CREATE INDEX IF NOT EXISTS jobs_engine_idx ON jobs(analysis_engine, created_at DESC);

PRAGMA user_version = 7;
COMMIT;
