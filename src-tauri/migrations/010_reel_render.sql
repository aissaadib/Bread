-- Smart Reel render provenance.
--
-- Additive only. Existing clip rows keep their current values and read as
-- "no render metadata" (`framing_mode` NULL, zero faces, no captions rendered,
-- unknown final duration), so History and Retry keep working untouched.
--
-- `framing_mode` is the framing that was actually rendered: `face` only when
-- Smart Reframe tracked a subject, otherwise `center` (with the reason in
-- `render_summary_json`). Captions are recorded separately because a transcript
-- can exist while a clip has no words in its own range.

BEGIN IMMEDIATE;

ALTER TABLE clip_exports ADD COLUMN smart_reframe INTEGER NOT NULL DEFAULT 1;
ALTER TABLE clip_exports ADD COLUMN caption_style TEXT NOT NULL DEFAULT 'bold';
ALTER TABLE clip_exports ADD COLUMN framing_mode TEXT;
ALTER TABLE clip_exports ADD COLUMN framing_faces INTEGER NOT NULL DEFAULT 0;
ALTER TABLE clip_exports ADD COLUMN captions_rendered INTEGER NOT NULL DEFAULT 0;
ALTER TABLE clip_exports ADD COLUMN final_duration_ms INTEGER;
ALTER TABLE clip_exports ADD COLUMN render_summary_json TEXT NOT NULL DEFAULT '{}';

PRAGMA user_version = 10;
COMMIT;
