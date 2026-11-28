use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use serde_json::Value;
use std::{fs, path::Path};

use crate::MediaInfo;

const INITIAL_SCHEMA: &str = include_str!("../migrations/001_initial.sql");
const CLIP_EXPORT_SCHEMA: &str = include_str!("../migrations/002_clip_exports.sql");
const SHORTFORM_EXPORT_SCHEMA: &str = include_str!("../migrations/003_shortform_exports.sql");
const AI_ANALYSIS_SCHEMA: &str = include_str!("../migrations/004_ai_analysis.sql");
const AI_PROVIDERS_SCHEMA: &str = include_str!("../migrations/005_ai_providers.sql");
const URL_IMPORT_SCHEMA: &str = include_str!("../migrations/006_url_import_publications.sql");
const CLIPSAI_ANALYSIS_SCHEMA: &str = include_str!("../migrations/007_clipsai_analysis.sql");
const AUTO_CLIPS_SCHEMA: &str = include_str!("../migrations/008_auto_clips.sql");
const YOUTUBE_SCHEMA: &str = include_str!("../migrations/009_youtube.sql");
const REEL_RENDER_SCHEMA: &str = include_str!("../migrations/010_reel_render.sql");

pub(crate) struct Database {
    pub(crate) connection: Connection,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryEntry {
    pub id: String,
    pub source_name: String,
    pub path: String,
    pub status: String,
    pub stage: String,
    pub progress: u8,
    pub created_at: String,
    pub error_message: Option<String>,
    pub notices: Vec<String>,
    pub analysis_engine: String,
    pub analysis_model: Option<String>,
    pub transcript_segments: u32,
    pub candidates: Vec<HistoryCandidate>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryCandidate {
    pub id: i64,
    pub start_ms: u64,
    pub peak_ms: u64,
    pub end_ms: u64,
    pub score: u8,
    pub signals: Vec<String>,
    pub explanation: String,
    pub title: String,
    pub title_source: String,
    pub clip_path: Option<String>,
    pub origin: String,
    pub boundary_source: Option<String>,
    pub segment_text: Option<String>,
    pub sentence_count: u32,
    pub speech_coverage: Option<f64>,
}

/// Everything the analysis panel needs to show a stored transcript.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisDetail {
    pub job_id: String,
    pub engine: String,
    pub model: Option<String>,
    pub status: String,
    pub transcript: Vec<Value>,
    pub segmentation: Value,
    pub stats: Value,
}

/// Where a registered source recording came from, when it was imported by URL.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadRecord {
    pub source_id: i64,
    pub canonical_url: String,
    pub webpage_url: Option<String>,
    pub title: Option<String>,
    pub uploader: Option<String>,
    pub extractor: Option<String>,
    pub format_id: Option<String>,
    pub height: Option<u64>,
    pub downloaded_at: String,
}

/// What Bread asked Postiz to publish, and what Postiz last reported.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Publication {
    pub id: String,
    pub export_id: String,
    pub provider: String,
    pub channel_id: String,
    pub channel_name: Option<String>,
    pub mode: String,
    pub scheduled_for: Option<String>,
    pub post_id: Option<String>,
    pub group_id: Option<String>,
    pub status: String,
    pub release_url: Option<String>,
    pub error_message: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

pub struct NewPublication<'a> {
    pub id: &'a str,
    pub export_id: &'a str,
    pub provider: &'a str,
    pub channel_id: &'a str,
    pub channel_name: Option<&'a str>,
    pub mode: &'a str,
    pub scheduled_for: Option<&'a str>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportRecord {
    pub id: String,
    pub batch_id: String,
    pub job_id: String,
    pub candidate_id: Option<i64>,
    pub source_path: String,
    pub title: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub peak_ms: u64,
    pub aspect: String,
    pub mode: String,
    pub crop_x: f64,
    pub crop_y: f64,
    pub captions: bool,
    pub crf: u8,
    pub output_path: Option<String>,
    pub status: String,
    pub stage: String,
    pub progress: u8,
    pub error_message: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub framing_mode: Option<String>,
    pub framing_faces: u32,
    pub captions_rendered: bool,
    pub final_duration_ms: Option<u64>,
    pub render_summary: Value,
    pub smart_reframe: bool,
    pub caption_style: String,
}

/// What the renderer actually produced, as reported by the export worker.
#[derive(Clone)]
pub struct ExportRenderDetails {
    pub framing_mode: String,
    pub framing_faces: u32,
    pub captions_rendered: bool,
    pub final_duration_ms: Option<u64>,
    pub summary: Value,
}

#[derive(Clone)]
pub struct NewExportRow {
    pub id: String,
    pub candidate_id: Option<i64>,
    pub title: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub peak_ms: u64,
}

pub struct JobSource {
    pub path: String,
    pub name: String,
    pub duration_ms: i64,
    pub transcript: Vec<Value>,
    pub status: String,
}

pub struct CandidateRecord {
    pub id: i64,
    pub start_ms: u64,
    pub peak_ms: u64,
    pub end_ms: u64,
    pub title: String,
}

impl Database {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Cannot create app data folder: {e}"))?;
        }
        let connection = Connection::open(path).map_err(|e| format!("Cannot open local database: {e}"))?;
        connection.busy_timeout(std::time::Duration::from_secs(5)).map_err(db_error)?;
        connection.pragma_update(None, "foreign_keys", "ON").map_err(db_error)?;
        connection.pragma_update(None, "journal_mode", "WAL").map_err(db_error)?;
        let mut version: i64 = connection.pragma_query_value(None, "user_version", |row| row.get(0)).map_err(db_error)?;
        if version == 0 {
            connection.execute_batch(INITIAL_SCHEMA).map_err(db_error)?;
            version = 1;
        }
        if version == 1 {
            connection.execute_batch(CLIP_EXPORT_SCHEMA).map_err(db_error)?;
            version = 2;
        }
        if version == 2 {
            connection.execute_batch(SHORTFORM_EXPORT_SCHEMA).map_err(db_error)?;
            version = 3;
        }
        if version == 3 {
            connection.execute_batch(AI_ANALYSIS_SCHEMA).map_err(db_error)?;
            version = 4;
        }
        if version == 4 {
            connection.execute_batch(AI_PROVIDERS_SCHEMA).map_err(db_error)?;
            version = 5;
        }
        if version == 5 {
            connection.execute_batch(URL_IMPORT_SCHEMA).map_err(db_error)?;
            version = 6;
        }
        if version == 6 {
            connection.execute_batch(CLIPSAI_ANALYSIS_SCHEMA).map_err(db_error)?;
            version = 7;
        }
        if version == 7 {
            connection.execute_batch(AUTO_CLIPS_SCHEMA).map_err(db_error)?;
            version = 8;
        }
        if version == 8 {
            connection.execute_batch(YOUTUBE_SCHEMA).map_err(db_error)?;
            version = 9;
        }
        if version == 9 {
            connection.execute_batch(REEL_RENDER_SCHEMA).map_err(db_error)?;
            version = 10;
        }
        if version > 10 {
            return Err(format!("Database version {version} is newer than this Bread build."));
        }
        connection.execute(
            "UPDATE jobs SET status='failed', stage='interrupted', error_code='app_closed', error_message='The previous analysis stopped before it finished.', updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE status IN ('queued','running','cancelling')",
            [],
        ).map_err(db_error)?;
        // No worker survives the desktop host, so an automatic job or clip that
        // was still in flight is left interrupted and retryable, never reported
        // as complete and never treated as a finished file.
        connection.execute(
            "UPDATE auto_jobs SET status='interrupted', stage='interrupted', message='Bread closed before this job finished.', updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE status IN ('queued','running','cancelling')",
            [],
        ).map_err(db_error)?;
        connection.execute(
            "UPDATE clip_exports SET status='failed', stage='failed', error_message='Bread closed before this clip finished. Retry it to render it again.', updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE status IN ('queued','waiting','preparing','rendering','finalizing','cancelling')",
            [],
        ).map_err(db_error)?;
        // An upload cannot be running while the desktop host is starting. Its
        // resumable session URL and byte offset are kept, so Retry continues the
        // same remote upload instead of creating a second video.
        let mut database = Self { connection };
        database.fail_unfinished_youtube_uploads()?;
        Ok(database)
    }

    pub(crate) fn register_source(&mut self, media: &MediaInfo) -> Result<i64, String> {
        let modified_unix_ms = fs::metadata(&media.path).ok()
            .and_then(|meta| meta.modified().ok())
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_millis().min(i64::MAX as u128) as i64)
            .unwrap_or_default();
        self.connection.execute(
            "INSERT INTO sources(path,name,duration_ms,size_bytes,width,height,frame_rate,video_codec,audio_codec,audio_tracks,modified_unix_ms) \
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11) \
             ON CONFLICT(path) DO UPDATE SET name=excluded.name,duration_ms=excluded.duration_ms,size_bytes=excluded.size_bytes,\
             width=excluded.width,height=excluded.height,frame_rate=excluded.frame_rate,video_codec=excluded.video_codec,\
             audio_codec=excluded.audio_codec,audio_tracks=excluded.audio_tracks,modified_unix_ms=excluded.modified_unix_ms",
            params![media.path, media.name, (media.duration_seconds * 1000.0).round() as i64,
                media.size_bytes.min(i64::MAX as u64) as i64, media.width.map(|v| v as i64), media.height.map(|v| v as i64),
                media.frame_rate, media.video_codec, media.audio_codec,
                media.audio_tracks.min(i64::MAX as u64) as i64, modified_unix_ms],
        ).map_err(db_error)?;
        self.connection.query_row("SELECT id FROM sources WHERE path=?1", [&media.path], |row| row.get(0)).map_err(db_error)
    }

    pub(crate) fn source_id(&self, path: &str) -> Result<Option<i64>, String> {
        self.connection.query_row("SELECT id FROM sources WHERE path=?1", [path], |row| row.get(0))
            .optional().map_err(db_error)
    }

    pub(crate) fn source_path_by_id(&self, source_id: i64) -> Result<Option<String>, String> {
        self.connection.query_row(
            "SELECT path FROM sources WHERE id=?1",
            [source_id],
            |row| row.get(0),
        ).optional().map_err(db_error)
    }

    pub(crate) fn source_duration_seconds(&self, source_id: i64) -> Result<f64, String> {
        self.connection.query_row(
            "SELECT duration_ms FROM sources WHERE id=?1",
            [source_id],
            |row| row.get::<_, i64>(0),
        ).map(|duration_ms| duration_ms.max(0) as f64 / 1000.0).map_err(db_error)
    }

    pub(crate) fn create_job(&mut self, id: &str, source_id: i64, config_json: &str) -> Result<(), String> {
        let analysis_version = serde_json::from_str::<serde_json::Value>(config_json)
            .ok()
            .and_then(|config| config.get("analysis_version").and_then(|value| value.as_str()).map(str::to_owned))
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
        self.connection.execute(
            "INSERT INTO jobs(id,source_id,status,stage,progress,analysis_version,config_json,analysis_engine) \
             VALUES(?1,?2,'queued','queued',0,?4,?3,'clipsai')",
            params![id, source_id, config_json, analysis_version],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_job_failed(&mut self, id: &str, code: &str, message: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE jobs SET status='failed',stage='failed',error_code=?2,error_message=?3,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, code, message],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn mark_cancelling(&mut self, id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE jobs SET status='cancelling',stage='cancelling',updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 AND status IN ('queued','running')",
            [id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn update_event(&mut self, event: &Value) -> Result<(), String> {
        let id = event.get("job_id").and_then(Value::as_str).ok_or("Worker event has no job_id")?;
        let kind = event.get("type").and_then(Value::as_str).ok_or("Worker event has no type")?;
        let progress = event.get("progress").and_then(Value::as_u64).unwrap_or(0).min(100) as i64;
        let stage = event.get("stage").and_then(Value::as_str).unwrap_or(kind);
        match kind {
            "candidate" => {
                let candidate = event.get("candidate").ok_or("Worker candidate payload is missing")?;
                let signals = candidate.get("signals").cloned().unwrap_or(Value::Array(Vec::new()));
                let evidence = candidate.get("evidence").cloned().unwrap_or(Value::Array(Vec::new()));
                self.connection.execute(
                    "INSERT OR REPLACE INTO candidates(job_id,start_ms,peak_ms,end_ms,score,signals_json,evidence_json,explanation,title,title_source,clip_path,origin,boundary_source,segment_text,sentence_count,speech_coverage) \
                     VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)",
                    params![id,
                        candidate.get("start_ms").and_then(Value::as_i64).unwrap_or(0),
                        candidate.get("peak_ms").and_then(Value::as_i64).unwrap_or(0),
                        candidate.get("end_ms").and_then(Value::as_i64).unwrap_or(0),
                        candidate.get("score").and_then(Value::as_i64).unwrap_or(0),
                        signals.to_string(), evidence.to_string(),
                        candidate.get("explanation").and_then(Value::as_str).unwrap_or("Detected event"),
                        candidate.get("title").and_then(Value::as_str).unwrap_or("Highlight"),
                        candidate.get("title_source").and_then(Value::as_str).unwrap_or("evidence_fallback"),
                        candidate.get("clip_path").and_then(Value::as_str),
                        candidate.get("origin").and_then(Value::as_str).unwrap_or("local"),
                        candidate.get("boundary_source").and_then(Value::as_str),
                        candidate.get("segment_text").and_then(Value::as_str),
                        candidate.get("sentence_count").and_then(Value::as_u64).unwrap_or(0) as i64,
                        candidate.get("speech_coverage").and_then(Value::as_f64)],
                ).map_err(db_error)?;
            }
            "stage" | "progress" => {
                self.connection.execute(
                    "UPDATE jobs SET status='running',stage=?2,progress=MAX(progress,?3),updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
                    params![id, stage, progress],
                ).map_err(db_error)?;
            }
            "complete" => {
                let notices = event.get("notices").cloned().unwrap_or(Value::Array(Vec::new())).to_string();
                let transcript = event.get("transcript").cloned().unwrap_or(Value::Array(Vec::new())).to_string();
                let segmentation = event.get("segmentation").cloned().unwrap_or(Value::Array(Vec::new())).to_string();
                let stats = event.get("stats").cloned().unwrap_or(Value::Object(Default::default()));
                let engine = stats.get("engine").and_then(Value::as_str).unwrap_or("clipsai");
                let model = stats.get("model").and_then(Value::as_str);
                let meta = stats.to_string();
                self.connection.execute(
                    "UPDATE jobs SET status='completed',stage='completed',progress=100,notices_json=?2,\
                     transcript_json=?3,segmentation_json=?4,analysis_meta_json=?5,\
                     analysis_engine=?6,analysis_model=?7,\
                     updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
                    params![id, notices, transcript, segmentation, meta, engine, model],
                ).map_err(db_error)?;
            }
            "cancelled" => {
                self.connection.execute(
                    "UPDATE jobs SET status='cancelled',stage='cancelled',updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
                    [id],
                ).map_err(db_error)?;
            }
            "error" => {
                let code = event.get("code").and_then(Value::as_str).unwrap_or("worker_error");
                let message = event.get("message").and_then(Value::as_str).unwrap_or("The analysis worker failed.");
                self.set_job_failed(id, code, message)?;
            }
            "notice" => {}
            _ => return Err(format!("Unknown worker event type: {kind}")),
        }
        Ok(())
    }

    pub(crate) fn history(&self) -> Result<Vec<HistoryEntry>, String> {
        let mut statement = self.connection.prepare(
            "SELECT j.id,s.name,s.path,j.status,j.stage,j.progress,j.created_at,j.error_message,j.notices_json, j.analysis_engine,j.analysis_model,j.transcript_json FROM jobs j JOIN sources s ON s.id=j.source_id ORDER BY j.created_at DESC LIMIT 50",
        ).map_err(db_error)?;
        let entries = statement.query_map([], |row| {
            let notices_json: String = row.get(8)?;
            let notices = serde_json::from_str(&notices_json).unwrap_or_default();
            let transcript_json: String = row.get(11)?;
            let transcript_segments = serde_json::from_str::<Value>(&transcript_json)
                .ok()
                .and_then(|value| value.as_array().map(|items| items.len()))
                .unwrap_or(0) as u32;
            Ok(HistoryEntry {
                id: row.get(0)?, source_name: row.get(1)?, path: row.get(2)?, status: row.get(3)?,
                stage: row.get(4)?, progress: row.get::<_, i64>(5)?.clamp(0, 100) as u8,
                created_at: row.get(6)?, error_message: row.get(7)?, notices,
                analysis_engine: row.get(9)?, analysis_model: row.get(10)?,
                transcript_segments,
                candidates: Vec::new(),
            })
        }).map_err(db_error)?;
        let mut history = Vec::new();
        for entry in entries {
            let mut entry = entry.map_err(db_error)?;
            entry.candidates = self.candidates(&entry.id)?;
            history.push(entry);
        }
        Ok(history)
    }

    pub(crate) fn candidates(&self, job_id: &str) -> Result<Vec<HistoryCandidate>, String> {
        let mut statement = self.connection.prepare(
            "SELECT id,start_ms,peak_ms,end_ms,score,signals_json,explanation,title,title_source,clip_path,origin,boundary_source,segment_text,sentence_count,speech_coverage FROM candidates WHERE job_id=?1 ORDER BY start_ms",
        ).map_err(db_error)?;
        let rows = statement.query_map([job_id], |row| {
            let raw_signals: String = row.get(5)?;
            let signals = serde_json::from_str(&raw_signals).unwrap_or_default();
            Ok(HistoryCandidate {
                id: row.get(0)?,
                start_ms: row.get::<_, i64>(1)?.max(0) as u64,
                peak_ms: row.get::<_, i64>(2)?.max(0) as u64,
                end_ms: row.get::<_, i64>(3)?.max(0) as u64,
                score: row.get::<_, i64>(4)?.clamp(0, 100) as u8,
                signals,
                explanation: row.get(6)?,
                title: row.get(7)?,
                title_source: row.get(8)?,
                clip_path: row.get(9)?,
                origin: row.get(10)?,
                boundary_source: row.get(11)?,
                segment_text: row.get(12)?,
                sentence_count: row.get::<_, i64>(13)?.max(0) as u32,
                speech_coverage: row.get(14)?,
            })
        }).map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    /// Remember where a downloaded recording came from. The canonical URL is
    /// unique, so a second import of the same link is visible, never silently
    /// duplicated.
    pub(crate) fn record_download(&mut self, source_id: i64, info: &Value) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO source_downloads(source_id,canonical_url,webpage_url,title,uploader,extractor,format_id,height) \
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8) \
             ON CONFLICT(source_id) DO UPDATE SET canonical_url=excluded.canonical_url,\
             webpage_url=excluded.webpage_url,title=excluded.title,uploader=excluded.uploader,\
             extractor=excluded.extractor,format_id=excluded.format_id,height=excluded.height",
            params![source_id,
                info.get("url").and_then(Value::as_str).unwrap_or_default(),
                info.get("webpage_url").and_then(Value::as_str),
                info.get("title").and_then(Value::as_str),
                info.get("uploader").and_then(Value::as_str),
                info.get("extractor").and_then(Value::as_str),
                info.get("format_id").and_then(Value::as_str),
                info.get("height").and_then(Value::as_u64).map(|value| value as i64)],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn download_by_url(&self, canonical_url: &str) -> Result<Option<DownloadRecord>, String> {
        self.connection.query_row(
            "SELECT source_id,canonical_url,webpage_url,title,uploader,extractor,format_id,height,downloaded_at \
             FROM source_downloads WHERE canonical_url=?1",
            [canonical_url], download_from_row,
        ).optional().map_err(db_error)
    }

    pub(crate) fn create_publication(&mut self, new: &NewPublication<'_>) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO publications(id,export_id,provider,channel_id,channel_name,mode,scheduled_for,status) \
             VALUES(?1,?2,?3,?4,?5,?6,?7,'uploading')",
            params![new.id, new.export_id, new.provider, new.channel_id, new.channel_name,
                    new.mode, new.scheduled_for],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn update_publication(&mut self, id: &str, status: &str, post_id: Option<&str>,
                                     group_id: Option<&str>, release_url: Option<&str>,
                                     error_message: Option<&str>) -> Result<(), String> {
        self.connection.execute(
            "UPDATE publications SET status=?2, post_id=COALESCE(?3,post_id),\
             group_id=COALESCE(?4,group_id), release_url=COALESCE(?5,release_url),\
             error_message=?6, updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, status, post_id, group_id, release_url, error_message],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn publication(&self, id: &str) -> Result<Option<Publication>, String> {
        self.connection.query_row(
            "SELECT id,export_id,provider,channel_id,channel_name,mode,scheduled_for,post_id,\
             group_id,status,release_url,error_message,created_at,updated_at \
             FROM publications WHERE id=?1",
            [id], publication_from_row,
        ).optional().map_err(db_error)
    }

    pub(crate) fn publications(&self, export_id: Option<&str>) -> Result<Vec<Publication>, String> {
        let mut statement = self.connection.prepare(
            "SELECT id,export_id,provider,channel_id,channel_name,mode,scheduled_for,post_id,\
             group_id,status,release_url,error_message,created_at,updated_at \
             FROM publications WHERE (?1 IS NULL OR export_id=?1) ORDER BY created_at DESC LIMIT 100",
        ).map_err(db_error)?;
        let rows = statement.query_map([export_id], publication_from_row).map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    /// A UTC window for the Postiz post list, computed by SQLite so the host
    /// needs no date library.
    pub(crate) fn iso_window(&self, past_days: i64, future_days: i64) -> Result<(String, String), String> {
        self.connection.query_row(
            "SELECT strftime('%Y-%m-%dT%H:%M:%fZ','now',?1), strftime('%Y-%m-%dT%H:%M:%fZ','now',?2)",
            params![format!("-{} days", past_days.clamp(0, 3650)),
                    format!("+{} days", future_days.clamp(0, 3650))],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).map_err(db_error)
    }

    pub(crate) fn setting(&self, key: &str) -> Result<Option<String>, String> {
        self.connection.query_row(
            "SELECT value FROM app_settings WHERE key=?1", [key], |row| row.get(0),
        ).optional().map_err(db_error)
    }

    pub(crate) fn set_setting(&mut self, key: &str, value: &str) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO app_settings(key,value) VALUES(?1,?2)\
             ON CONFLICT(key) DO UPDATE SET value=excluded.value,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            params![key, value],
        ).map_err(db_error)?;
        Ok(())
    }

    /// Engine, transcript and segmentation stored for one analysis job.
    pub(crate) fn analysis_detail(&self, job_id: &str) -> Result<Option<AnalysisDetail>, String> {
        self.connection.query_row(
            "SELECT j.id,j.analysis_engine,j.analysis_model,j.status,j.transcript_json,j.segmentation_json,j.analysis_meta_json FROM jobs j WHERE j.id=?1",
            [job_id],
            |row| {
                let transcript_json: String = row.get(4)?;
                let segmentation_json: String = row.get(5)?;
                let meta_json: String = row.get(6)?;
                Ok(AnalysisDetail {
                    job_id: row.get(0)?,
                    engine: row.get(1)?,
                    model: row.get(2)?,
                    status: row.get(3)?,
                    transcript: serde_json::from_str(&transcript_json).unwrap_or_default(),
                    segmentation: serde_json::from_str(&segmentation_json)
                        .unwrap_or(Value::Array(Vec::new())),
                    stats: serde_json::from_str(&meta_json)
                        .unwrap_or(Value::Object(Default::default())),
                })
            },
        ).optional().map_err(db_error)
    }

    pub(crate) fn job_source(&self, job_id: &str) -> Result<Option<JobSource>, String> {
        self.connection.query_row(
            "SELECT s.path,s.name,s.duration_ms,j.transcript_json,j.status
             FROM jobs j JOIN sources s ON s.id=j.source_id WHERE j.id=?1",
            [job_id],
            |row| {
                let transcript_json: String = row.get(3)?;
                let transcript = serde_json::from_str(&transcript_json).unwrap_or_default();
                Ok(JobSource {
                    path: row.get(0)?, name: row.get(1)?,
                    duration_ms: row.get(2)?, transcript, status: row.get(4)?,
                })
            },
        ).optional().map_err(db_error)
    }

    pub(crate) fn transcript(&self, job_id: &str) -> Result<Vec<Value>, String> {
        let raw: Option<String> = self.connection.query_row(
            "SELECT transcript_json FROM jobs WHERE id=?1", [job_id], |row| row.get(0),
        ).optional().map_err(db_error)?;
        Ok(raw.and_then(|value| serde_json::from_str(&value).ok()).unwrap_or_default())
    }

    pub(crate) fn candidate_for_export(&self, job_id: &str, candidate_id: Option<i64>,
                                       peak_ms: u64) -> Result<Option<CandidateRecord>, String> {
        if let Some(id) = candidate_id {
            let found = self.connection.query_row(
                "SELECT id,start_ms,peak_ms,end_ms,title FROM candidates WHERE id=?1 AND job_id=?2",
                params![id, job_id],
                |row| Ok(CandidateRecord {
                    id: row.get(0)?,
                    start_ms: row.get::<_, i64>(1)?.max(0) as u64,
                    peak_ms: row.get::<_, i64>(2)?.max(0) as u64,
                    end_ms: row.get::<_, i64>(3)?.max(0) as u64,
                    title: row.get(4)?,
                }),
            ).optional().map_err(db_error)?;
            if found.is_some() {
                return Ok(found);
            }
        }
        self.connection.query_row(
            "SELECT id,start_ms,peak_ms,end_ms,title FROM candidates WHERE job_id=?1 AND peak_ms=?2 ORDER BY id LIMIT 1",
            params![job_id, peak_ms as i64],
            |row| Ok(CandidateRecord {
                id: row.get(0)?,
                start_ms: row.get::<_, i64>(1)?.max(0) as u64,
                peak_ms: row.get::<_, i64>(2)?.max(0) as u64,
                end_ms: row.get::<_, i64>(3)?.max(0) as u64,
                title: row.get(4)?,
            }),
        ).optional().map_err(db_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_exports(&mut self, batch_id: &str, job_id: &str, source_path: &str,
                                 aspect: &str, mode: &str, crop_x: f64, crop_y: f64,
                                 captions: bool, crf: u8, caption_style: &str,
                                 smart_reframe: bool, rows: &[NewExportRow]) -> Result<(), String> {
        let transaction = self.connection.transaction().map_err(db_error)?;
        for row in rows {
            transaction.execute(
                "INSERT INTO clip_exports(id,batch_id,job_id,candidate_id,source_path,title,start_ms,end_ms,peak_ms,\
                 aspect,mode,crop_x,crop_y,captions,crf,status,stage,smart_reframe,caption_style) \
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,'queued','waiting',?16,?17)",
                params![row.id, batch_id, job_id, row.candidate_id, source_path, row.title,
                        row.start_ms as i64, row.end_ms as i64, row.peak_ms as i64,
                        aspect, mode, crop_x, crop_y, if captions { 1 } else { 0 }, crf as i64,
                        if smart_reframe { 1 } else { 0 }, caption_style],
            ).map_err(db_error)?;
        }
        transaction.commit().map_err(db_error)
    }

    pub(crate) fn exports_for_batch(&self, batch_id: &str) -> Result<Vec<ExportRecord>, String> {
        let mut statement = self.connection.prepare(
            "SELECT id,batch_id,job_id,candidate_id,source_path,title,start_ms,end_ms,peak_ms,\
             aspect,mode,crop_x,crop_y,captions,crf,output_path,status,stage,progress,error_message,\
             created_at,updated_at,framing_mode,framing_faces,captions_rendered,final_duration_ms,\
             render_summary_json,smart_reframe,caption_style FROM clip_exports \
             WHERE batch_id=?1 ORDER BY created_at,rowid",
        ).map_err(db_error)?;
        let rows = statement.query_map([batch_id], export_from_row).map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    pub(crate) fn list_exports(&self, job_id: Option<&str>, limit: u32) -> Result<Vec<ExportRecord>, String> {
        let mut statement = self.connection.prepare(
            "SELECT id,batch_id,job_id,candidate_id,source_path,title,start_ms,end_ms,peak_ms,\
             aspect,mode,crop_x,crop_y,captions,crf,output_path,status,stage,progress,error_message,\
             created_at,updated_at,framing_mode,framing_faces,captions_rendered,final_duration_ms,\
             render_summary_json,smart_reframe,caption_style FROM clip_exports \
             WHERE (?1 IS NULL OR job_id=?1) ORDER BY created_at DESC,rowid DESC LIMIT ?2",
        ).map_err(db_error)?;
        let rows = statement.query_map(params![job_id, limit.clamp(1, 200) as i64], export_from_row)
            .map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    pub(crate) fn export_record(&self, id: &str) -> Result<Option<ExportRecord>, String> {
        self.connection.query_row(
            "SELECT id,batch_id,job_id,candidate_id,source_path,title,start_ms,end_ms,peak_ms,\
             aspect,mode,crop_x,crop_y,captions,crf,output_path,status,stage,progress,error_message,\
             created_at,updated_at,framing_mode,framing_faces,captions_rendered,final_duration_ms,\
             render_summary_json,smart_reframe,caption_style FROM clip_exports WHERE id=?1",
            [id], export_from_row,
        ).optional().map_err(db_error)
    }

    pub(crate) fn update_export_started(&mut self, id: &str, output_path: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET output_path=?2,status='preparing',stage='preparing',progress=0,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, output_path],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn update_export_progress(&mut self, id: &str, progress: u8) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='rendering',stage='rendering',progress=?2,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 AND status NOT IN ('completed','failed','cancelled')",
            params![id, progress.clamp(0, 100) as i64],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn update_export_stage(&mut self, id: &str, stage: &str) -> Result<(), String> {
        let status = match stage {
            "finalizing" => "finalizing",
            "preparing" => "preparing",
            _ => "rendering",
        };
        self.connection.execute(
            "UPDATE clip_exports SET status=?2,stage=?3,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') \
             WHERE id=?1 AND status NOT IN ('completed','failed','cancelled')",
            params![id, status, stage],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn complete_export(&mut self, id: &str, output_path: &str,
                                  details: &ExportRenderDetails) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET output_path=?2,status='completed',stage='completed',progress=100,\
             framing_mode=?3,framing_faces=?4,captions_rendered=?5,final_duration_ms=?6,\
             render_summary_json=?7,error_message=NULL,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, output_path, details.framing_mode,
                    details.framing_faces as i64,
                    if details.captions_rendered { 1 } else { 0 },
                    details.final_duration_ms.map(|value| value as i64),
                    serde_json::to_string(&details.summary).unwrap_or_else(|_| "{}".to_string())],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn fail_export(&mut self, id: &str, message: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='failed',stage='failed',error_message=?2,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, message],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn cancel_export_row(&mut self, id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='cancelled',stage='cancelled',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1 \
             AND status NOT IN ('completed','failed')",
            [id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn cancel_remaining_exports(&mut self, batch_id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='cancelled',stage='cancelled',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE batch_id=?1 \
             AND status NOT IN ('completed','failed','cancelled')",
            [batch_id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn fail_remaining_exports(&mut self, batch_id: &str, message: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='failed',stage='failed',error_message=?2,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE batch_id=?1 \
             AND status NOT IN ('completed','failed','cancelled')",
            params![batch_id, message],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn mark_batch_cancelling(&mut self, batch_id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET status='cancelling',stage='cancelling',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE batch_id=?1 \
             AND status NOT IN ('completed','failed','cancelled')",
            [batch_id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn reset_export_for_retry(&mut self, id: &str, batch_id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE clip_exports SET batch_id=?2,status='queued',stage='waiting',progress=0,\
             output_path=NULL,error_message=NULL,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, batch_id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_start(&mut self, id: &str, url: &str) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO auto_jobs(id,url,status,stage,progress) VALUES(?1,?2,'running','validating',0)",
            params![id, url],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_title(&mut self, id: &str, canonical_url: &str, title: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE auto_jobs SET canonical_url=?2,title=?3,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, canonical_url, title],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_stage(&mut self, id: &str, stage: &str, progress: u8, message: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE auto_jobs SET status='running',stage=?2,progress=MAX(progress,?3),message=?4,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, stage, progress.min(100) as i64, message],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_source(&mut self, id: &str, source_id: i64, analysis_job_id: &str,
                                  output_dir: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE auto_jobs SET source_id=?2,analysis_job_id=?3,output_dir=?4,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, source_id, analysis_job_id, output_dir],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_batch(&mut self, id: &str, batch_id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE auto_jobs SET export_batch_id=?2,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, batch_id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_job_finish(&mut self, id: &str, status: &str, message: &str,
                                  error: Option<&str>) -> Result<(), String> {
        self.connection.execute(
            "UPDATE auto_jobs SET status=?2,stage=?2,progress=CASE WHEN ?2='completed' THEN 100 ELSE progress END,\
             message=?3,error_message=?4,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, status, message, error],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn auto_output_dir(&self, id: &str) -> Result<Option<String>, String> {
        self.connection.query_row(
            "SELECT output_dir FROM auto_jobs WHERE id=?1",
            [id],
            |row| row.get::<_, Option<String>>(0),
        ).optional().map_err(db_error).map(|value| value.flatten())
    }
}

fn export_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ExportRecord> {
    Ok(ExportRecord {
        id: row.get(0)?,
        batch_id: row.get(1)?,
        job_id: row.get(2)?,
        candidate_id: row.get(3)?,
        source_path: row.get(4)?,
        title: row.get(5)?,
        start_ms: row.get::<_, i64>(6)?.max(0) as u64,
        end_ms: row.get::<_, i64>(7)?.max(0) as u64,
        peak_ms: row.get::<_, i64>(8)?.max(0) as u64,
        aspect: row.get(9)?,
        mode: row.get(10)?,
        crop_x: row.get(11)?,
        crop_y: row.get(12)?,
        captions: row.get::<_, i64>(13)? != 0,
        crf: row.get::<_, i64>(14)?.clamp(0, 100) as u8,
        output_path: row.get(15)?,
        status: row.get(16)?,
        stage: row.get(17)?,
        progress: row.get::<_, i64>(18)?.clamp(0, 100) as u8,
        error_message: row.get(19)?,
        created_at: row.get(20)?,
        updated_at: row.get(21)?,
        framing_mode: row.get(22)?,
        framing_faces: row.get::<_, i64>(23)?.max(0) as u32,
        captions_rendered: row.get::<_, i64>(24)? != 0,
        final_duration_ms: row.get::<_, Option<i64>>(25)?.map(|value| value.max(0) as u64),
        render_summary: row.get::<_, String>(26)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or(Value::Null),
        smart_reframe: row.get::<_, i64>(27)? != 0,
        caption_style: row.get(28)?,
    })
}

fn download_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DownloadRecord> {
    Ok(DownloadRecord {
        source_id: row.get(0)?,
        canonical_url: row.get(1)?,
        webpage_url: row.get(2)?,
        title: row.get(3)?,
        uploader: row.get(4)?,
        extractor: row.get(5)?,
        format_id: row.get(6)?,
        height: row.get::<_, Option<i64>>(7)?.map(|value| value.max(0) as u64),
        downloaded_at: row.get(8)?,
    })
}

fn publication_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Publication> {
    Ok(Publication {
        id: row.get(0)?,
        export_id: row.get(1)?,
        provider: row.get(2)?,
        channel_id: row.get(3)?,
        channel_name: row.get(4)?,
        mode: row.get(5)?,
        scheduled_for: row.get(6)?,
        post_id: row.get(7)?,
        group_id: row.get(8)?,
        status: row.get(9)?,
        release_url: row.get(10)?,
        error_message: row.get(11)?,
        created_at: row.get(12)?,
        updated_at: row.get(13)?,
    })
}

fn db_error(error: rusqlite::Error) -> String {
    format!("Local database error: {error}")
}
