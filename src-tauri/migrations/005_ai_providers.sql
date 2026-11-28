-- Multi-provider AI: provenance and failure diagnostics.
-- API keys are still never stored here; each profile keeps its own Windows
-- Credential Manager entry (Bread/Provider/<profile id>).

BEGIN IMMEDIATE;

ALTER TABLE jobs ADD COLUMN ai_provider TEXT;
ALTER TABLE jobs ADD COLUMN ai_input_mode TEXT;

ALTER TABLE candidates ADD COLUMN ai_provider TEXT;
ALTER TABLE candidates ADD COLUMN ai_model TEXT;
ALTER TABLE candidates ADD COLUMN ai_is_highlight INTEGER;

ALTER TABLE ai_assessments ADD COLUMN provider TEXT;
ALTER TABLE ai_assessments ADD COLUMN input_mode TEXT;
ALTER TABLE ai_assessments ADD COLUMN peak_offset_seconds REAL;
ALTER TABLE ai_assessments ADD COLUMN error_code TEXT;
ALTER TABLE ai_assessments ADD COLUMN error_message TEXT;

PRAGMA user_version = 5;
COMMIT;
