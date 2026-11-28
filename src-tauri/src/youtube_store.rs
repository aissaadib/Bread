//! YouTube publishing ledger: the persistence half of the integration.
//!
//! Kept beside `storage.rs` (same `Database`, same connection) so the YouTube
//! feature can grow without another 400 lines in the schema module. Nothing
//! here stores OAuth material: the refresh token and the Google client secret
//! live in Windows Credential Manager, and these rows only describe the public
//! channel identity and the state of one upload.

use rusqlite::{params, OptionalExtension};
use serde::Serialize;
use serde_json::Value;

use crate::storage::Database;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeAccount {
    pub channel_id: String,
    pub channel_title: String,
    pub channel_handle: Option<String>,
    pub avatar_url: Option<String>,
    pub scopes: String,
    pub connected_at: String,
    pub refreshed_at: Option<String>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeUpload {
    pub id: String,
    pub export_id: String,
    pub source_id: Option<i64>,
    pub file_path: String,
    pub file_size_bytes: Option<u64>,
    pub channel_id: Option<String>,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub category_id: String,
    pub privacy: String,
    pub made_for_kids: Option<bool>,
    pub metadata_source: String,
    pub state: String,
    pub stage: String,
    pub progress: u8,
    pub bytes_sent: u64,
    pub video_id: Option<String>,
    pub video_url: Option<String>,
    pub processing_status: Option<String>,
    pub processing_progress: Option<i64>,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub attempts: i64,
    pub uploaded_at: Option<String>,
    pub processed_at: Option<String>,
    pub local_deleted_at: Option<String>,
    pub local_delete_verified: bool,
    pub created_at: String,
    pub updated_at: String,
    /// The resumable session URL, kept so a restart can continue the transfer
    /// instead of creating a second remote video.
    pub upload_url: Option<String>,
}

/// One rendered clip as the publishing queue sees it.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueueClip {
    pub export_id: String,
    pub job_id: String,
    pub source_id: i64,
    pub clip_title: String,
    pub source_path: String,
    pub source_name: String,
    pub source_title: Option<String>,
    pub uploader: Option<String>,
    pub segment_text: Option<String>,
    pub start_ms: u64,
    pub end_ms: u64,
    pub output_path: Option<String>,
    pub created_at: String,
    /// The written frame of the render: `vertical`, `square` or `original`.
    pub aspect: String,
    pub upload: Option<YoutubeUpload>,
}

/// How YouTube will see one rendered clip: the frame it was written in and how
/// long it runs. Shorts are square or vertical and at most three minutes.
#[derive(Clone, Debug)]
pub struct ShortsFacts {
    pub aspect: String,
    pub duration_ms: u64,
    pub width: i64,
    pub height: i64,
}

#[derive(Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeStorageTotals {
    pub recovered_bytes: u64,
    pub removed_clips: u64,
    pub removed_sources: u64,
    pub uploaded_clips: u64,
    pub pending_uploads: u64,
}

pub struct NewYoutubeUpload<'a> {
    pub id: &'a str,
    pub export_id: &'a str,
    pub source_id: Option<i64>,
    pub file_path: &'a str,
    pub file_size_bytes: Option<u64>,
    pub title: &'a str,
    pub description: &'a str,
    pub tags_json: &'a str,
    pub category_id: &'a str,
    pub privacy: &'a str,
    pub made_for_kids: Option<bool>,
    pub metadata_source: &'a str,
}

const UPLOAD_COLUMNS: &str = "id,export_id,source_id,file_path,file_size_bytes,channel_id,title,description,tags_json,category_id,privacy,made_for_kids,metadata_source,state,stage,progress,bytes_sent,video_id,video_url,processing_status,processing_progress,error_code,error_message,attempts,uploaded_at,processed_at,local_deleted_at,local_delete_verified,created_at,updated_at,upload_url";

fn db_error(error: rusqlite::Error) -> String {
    format!("Local database error: {error}")
}

fn youtube_upload_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<YoutubeUpload> {
    let tags_json: String = row.get(8)?;
    Ok(YoutubeUpload {
        id: row.get(0)?,
        export_id: row.get(1)?,
        source_id: row.get(2)?,
        file_path: row.get(3)?,
        file_size_bytes: row.get::<_, Option<i64>>(4)?.map(|value| value.max(0) as u64),
        channel_id: row.get(5)?,
        title: row.get(6)?,
        description: row.get(7)?,
        tags: serde_json::from_str(&tags_json).unwrap_or_default(),
        category_id: row.get(9)?,
        privacy: row.get(10)?,
        made_for_kids: row.get::<_, Option<i64>>(11)?.map(|value| value != 0),
        metadata_source: row.get(12)?,
        state: row.get(13)?,
        stage: row.get(14)?,
        progress: row.get::<_, i64>(15)?.clamp(0, 100) as u8,
        bytes_sent: row.get::<_, i64>(16)?.max(0) as u64,
        video_id: row.get(17)?,
        video_url: row.get(18)?,
        processing_status: row.get(19)?,
        processing_progress: row.get(20)?,
        error_code: row.get(21)?,
        error_message: row.get(22)?,
        attempts: row.get(23)?,
        uploaded_at: row.get(24)?,
        processed_at: row.get(25)?,
        local_deleted_at: row.get(26)?,
        local_delete_verified: row.get::<_, i64>(27)? != 0,
        created_at: row.get(28)?,
        updated_at: row.get(29)?,
        upload_url: row.get(30)?,
    })
}

impl Database {
    pub(crate) fn youtube_account(&self) -> Result<Option<YoutubeAccount>, String> {
        self.connection.query_row(
            "SELECT channel_id,channel_title,channel_handle,avatar_url,scopes,connected_at,refreshed_at \
             FROM youtube_account WHERE id=1 AND disconnected_at IS NULL",
            [],
            |row| Ok(YoutubeAccount {
                channel_id: row.get(0)?,
                channel_title: row.get(1)?,
                channel_handle: row.get(2)?,
                avatar_url: row.get(3)?,
                scopes: row.get(4)?,
                connected_at: row.get(5)?,
                refreshed_at: row.get(6)?,
            }),
        ).optional().map_err(db_error)
    }

    pub(crate) fn save_youtube_account(&mut self, channel_id: &str, channel_title: &str,
                                       channel_handle: Option<&str>, avatar_url: Option<&str>,
                                       scopes: &str) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO youtube_account(id,channel_id,channel_title,channel_handle,avatar_url,scopes,connected_at,refreshed_at,disconnected_at) \
             VALUES(1,?1,?2,?3,?4,?5,strftime('%Y-%m-%dT%H:%M:%fZ','now'),strftime('%Y-%m-%dT%H:%M:%fZ','now'),NULL) \
             ON CONFLICT(id) DO UPDATE SET channel_id=excluded.channel_id,channel_title=excluded.channel_title,\
             channel_handle=excluded.channel_handle,avatar_url=excluded.avatar_url,scopes=excluded.scopes,\
             refreshed_at=excluded.refreshed_at,disconnected_at=NULL",
            params![channel_id, channel_title, channel_handle, avatar_url, scopes],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn touch_youtube_account(&mut self, channel_id: &str, channel_title: &str,
                                        channel_handle: Option<&str>, avatar_url: Option<&str>)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_account SET channel_id=?1,channel_title=?2,channel_handle=?3,avatar_url=?4,\
             refreshed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=1",
            params![channel_id, channel_title, channel_handle, avatar_url],
        ).map_err(db_error)?;
        Ok(())
    }

    /// Forgetting the channel row does not touch upload history: every upload
    /// keeps its own `video_id` and URL.
    pub(crate) fn clear_youtube_account(&mut self) -> Result<(), String> {
        self.connection.execute("DELETE FROM youtube_account WHERE id=1", []).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn youtube_upload(&self, id: &str) -> Result<Option<YoutubeUpload>, String> {
        self.connection.query_row(
            &format!("SELECT {UPLOAD_COLUMNS} FROM youtube_uploads WHERE id=?1"),
            [id], youtube_upload_from_row,
        ).optional().map_err(db_error)
    }

    pub(crate) fn youtube_upload_for_export(&self, export_id: &str)
        -> Result<Option<YoutubeUpload>, String> {
        self.connection.query_row(
            &format!("SELECT {UPLOAD_COLUMNS} FROM youtube_uploads WHERE export_id=?1"),
            [export_id], youtube_upload_from_row,
        ).optional().map_err(db_error)
    }

    /// The frame and length of one render, used to know whether YouTube will
    /// treat it as a Short before Bread promises one.
    pub(crate) fn export_shorts_facts(&self, export_id: &str) -> Result<Option<ShortsFacts>, String> {
        self.connection.query_row(
            "SELECT e.aspect,e.start_ms,e.end_ms,COALESCE(s.width,0),COALESCE(s.height,0) \
             FROM clip_exports e JOIN jobs j ON j.id=e.job_id JOIN sources s ON s.id=j.source_id \
             WHERE e.id=?1",
            [export_id],
            |row| Ok(ShortsFacts {
                aspect: row.get(0)?,
                duration_ms: (row.get::<_, i64>(2)? - row.get::<_, i64>(1)?).max(0) as u64,
                width: row.get(3)?,
                height: row.get(4)?,
            }),
        ).optional().map_err(db_error)
    }

    /// Replace only the description: the generated-vs-edited provenance stays as
    /// it was, because adding the Shorts hashtag is not a user edit.
    pub(crate) fn set_youtube_description(&mut self, id: &str, description: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET description=?2,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, description],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn list_youtube_uploads(&self, limit: u32) -> Result<Vec<YoutubeUpload>, String> {
        let mut statement = self.connection.prepare(&format!(
            "SELECT {UPLOAD_COLUMNS} FROM youtube_uploads ORDER BY created_at DESC, rowid DESC LIMIT ?1"
        )).map_err(db_error)?;
        let rows = statement.query_map(params![limit.clamp(1, 200) as i64], youtube_upload_from_row)
            .map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    pub(crate) fn insert_youtube_upload(&mut self, entry: &NewYoutubeUpload<'_>) -> Result<(), String> {
        self.connection.execute(
            "INSERT INTO youtube_uploads(id,export_id,source_id,file_path,file_size_bytes,title,description,\
             tags_json,category_id,privacy,made_for_kids,metadata_source,state,stage,progress) \
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,'draft','draft',0)",
            params![entry.id, entry.export_id, entry.source_id, entry.file_path,
                    entry.file_size_bytes.map(|value| value.min(i64::MAX as u64) as i64),
                    entry.title, entry.description, entry.tags_json, entry.category_id,
                    entry.privacy, entry.made_for_kids.map(|value| if value { 1 } else { 0 }),
                    entry.metadata_source],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn update_youtube_metadata(&mut self, id: &str, title: &str, description: &str,
                                          tags_json: &str, category_id: &str, privacy: &str,
                                          made_for_kids: Option<bool>) -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET title=?2,description=?3,tags_json=?4,category_id=?5,privacy=?6,\
             made_for_kids=?7,metadata_source='edited',updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, title, description, tags_json, category_id, privacy,
                    made_for_kids.map(|value| if value { 1 } else { 0 })],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_state(&mut self, id: &str, state: &str, stage: &str, progress: u8)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET state=?2,stage=?3,progress=?4,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, state, stage, progress.clamp(0, 100) as i64],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_session(&mut self, id: &str, upload_url: &str, bytes_sent: u64)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET upload_url=?2,bytes_sent=?3,state='uploading',stage='uploading',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, upload_url, bytes_sent.min(i64::MAX as u64) as i64],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_progress(&mut self, id: &str, bytes_sent: u64, progress: u8)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET bytes_sent=?2,progress=?3,state='uploading',stage='uploading',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, bytes_sent.min(i64::MAX as u64) as i64, progress.clamp(0, 100) as i64],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_video(&mut self, id: &str, video_id: &str, video_url: &str, channel_id: &str)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET video_id=?2,video_url=?3,channel_id=?4,state='uploaded',stage='uploaded',\
             progress=100,uploaded_at=strftime('%Y-%m-%dT%H:%M:%fZ','now'),\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, video_id, video_url, channel_id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_processing(&mut self, id: &str, status: &str, progress: Option<i64>)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET processing_status=?2,processing_progress=?3,state='processing',\
             stage='processing',updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, status, progress],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_succeeded(&mut self, id: &str) -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET state='succeeded',stage='succeeded',progress=100,\
             processing_status='succeeded',processed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now'),\
             error_code=NULL,error_message=NULL,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            [id],
        ).map_err(db_error)?;
        Ok(())
    }

    pub(crate) fn set_youtube_error(&mut self, id: &str, code: &str, message: &str, state: &str)
        -> Result<(), String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET state=?4,stage=?4,error_code=?2,error_message=?3,\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![id, code, message, state],
        ).map_err(db_error)?;
        Ok(())
    }

    /// Called once at startup: an upload that was mid-flight when the window
    /// closed becomes retryable. Its resumable session URL and byte offset are
    /// kept, so Retry continues the transfer instead of starting another video.
    pub(crate) fn fail_unfinished_youtube_uploads(&mut self) -> Result<usize, String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET state='failed',stage='failed',error_code='interrupted',\
             error_message='Bread closed before this upload finished. Retry to resume it.',\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') \
             WHERE state IN ('queued','preparing','uploading')",
            [],
        ).map_err(db_error)
    }

    pub(crate) fn bump_youtube_attempts(&mut self, id: &str) -> Result<i64, String> {
        self.connection.execute(
            "UPDATE youtube_uploads SET attempts=attempts+1,updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            [id],
        ).map_err(db_error)?;
        self.connection.query_row("SELECT attempts FROM youtube_uploads WHERE id=?1", [id], |row| row.get(0))
            .map_err(db_error)
    }

    /// Record a verified local removal on the upload and on the export row, so
    /// history keeps showing the clip while the MP4 is gone.
    pub(crate) fn mark_local_deleted(&mut self, upload_id: &str, export_id: &str, bytes: u64)
        -> Result<(), String> {
        let transaction = self.connection.transaction().map_err(db_error)?;
        transaction.execute(
            "UPDATE youtube_uploads SET local_deleted_at=strftime('%Y-%m-%dT%H:%M:%fZ','now'),\
             local_delete_verified=1,file_size_bytes=COALESCE(file_size_bytes,?2),\
             updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            params![upload_id, bytes.min(i64::MAX as u64) as i64],
        ).map_err(db_error)?;
        transaction.execute(
            "UPDATE clip_exports SET local_deleted_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            [export_id],
        ).map_err(db_error)?;
        transaction.commit().map_err(db_error)
    }

    pub(crate) fn mark_source_deleted(&mut self, source_id: i64) -> Result<(), String> {
        self.connection.execute(
            "UPDATE sources SET local_deleted_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?1",
            [source_id],
        ).map_err(db_error)?;
        Ok(())
    }

    /// Only a recording Bread downloaded itself can ever be cleaned up.
    pub(crate) fn source_came_from_url(&self, source_id: i64) -> Result<bool, String> {
        self.connection.query_row(
            "SELECT 1 FROM source_downloads WHERE source_id=?1", [source_id], |_| Ok(()),
        ).optional().map_err(db_error).map(|value| value.is_some())
    }

    /// Every rendered clip with its upload row, newest first.
    pub(crate) fn queue_clips(&self, limit: u32) -> Result<Vec<QueueClip>, String> {
        let mut statement = self.connection.prepare(
            "SELECT e.id,e.job_id,s.id,e.title,e.source_path,s.name,d.title,d.uploader,c.segment_text,\
             e.start_ms,e.end_ms,e.output_path,e.created_at,e.aspect \
             FROM clip_exports e \
             JOIN jobs j ON j.id=e.job_id \
             JOIN sources s ON s.id=j.source_id \
             LEFT JOIN candidates c ON c.id=e.candidate_id \
             LEFT JOIN source_downloads d ON d.source_id=s.id \
             WHERE e.status='completed' AND e.output_path IS NOT NULL \
             ORDER BY e.created_at DESC, e.rowid DESC LIMIT ?1",
        ).map_err(db_error)?;
        let rows = statement.query_map(params![limit.clamp(1, 200) as i64], |row| {
            Ok(QueueClip {
                export_id: row.get(0)?,
                job_id: row.get(1)?,
                source_id: row.get(2)?,
                clip_title: row.get(3)?,
                source_path: row.get(4)?,
                source_name: row.get(5)?,
                source_title: row.get(6)?,
                uploader: row.get(7)?,
                segment_text: row.get(8)?,
                start_ms: row.get::<_, i64>(9)?.max(0) as u64,
                end_ms: row.get::<_, i64>(10)?.max(0) as u64,
                output_path: row.get(11)?,
                created_at: row.get(12)?,
                aspect: row.get(13)?,
                upload: None,
            })
        }).map_err(db_error)?;
        let mut clips = rows.collect::<Result<Vec<_>, _>>().map_err(db_error)?;
        for clip in clips.iter_mut() {
            clip.upload = self.youtube_upload_for_export(&clip.export_id)?;
        }
        Ok(clips)
    }

    /// Words actually spoken inside one clip, used when the candidate row has no
    /// stored segment text.
    pub(crate) fn transcript_excerpt(&self, job_id: &str, start_ms: u64, end_ms: u64)
        -> Result<Option<String>, String> {
        let raw: Option<String> = self.connection.query_row(
            "SELECT transcript_json FROM jobs WHERE id=?1", [job_id], |row| row.get(0),
        ).optional().map_err(db_error)?;
        let Some(raw) = raw else { return Ok(None) };
        let Ok(segments) = serde_json::from_str::<Vec<Value>>(&raw) else { return Ok(None) };
        let start = start_ms as f64 / 1000.0;
        let end = end_ms as f64 / 1000.0;
        let mut parts: Vec<String> = Vec::new();
        for segment in segments {
            let segment_start = segment.get("start_seconds").and_then(Value::as_f64).unwrap_or(0.0);
            let segment_end = segment.get("end_seconds").and_then(Value::as_f64).unwrap_or(segment_start);
            if segment_end < start || segment_start > end {
                continue;
            }
            if let Some(text) = segment.get("text").and_then(Value::as_str) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_string());
                }
            }
        }
        if parts.is_empty() { Ok(None) } else { Ok(Some(parts.join(" "))) }
    }

    pub(crate) fn youtube_storage_totals(&self) -> Result<YoutubeStorageTotals, String> {
        let mut totals = YoutubeStorageTotals::default();
        totals.recovered_bytes = self.connection.query_row(
            "SELECT COALESCE(SUM(file_size_bytes),0) FROM youtube_uploads WHERE local_deleted_at IS NOT NULL",
            [], |row| row.get::<_, i64>(0),
        ).map_err(db_error)?.max(0) as u64;
        totals.removed_clips = self.connection.query_row(
            "SELECT COUNT(*) FROM youtube_uploads WHERE local_deleted_at IS NOT NULL",
            [], |row| row.get::<_, i64>(0),
        ).map_err(db_error)?.max(0) as u64;
        totals.uploaded_clips = self.connection.query_row(
            "SELECT COUNT(*) FROM youtube_uploads WHERE video_id IS NOT NULL",
            [], |row| row.get::<_, i64>(0),
        ).map_err(db_error)?.max(0) as u64;
        totals.pending_uploads = self.connection.query_row(
            "SELECT COUNT(*) FROM youtube_uploads WHERE state IN ('queued','preparing','uploading','uploaded','processing')",
            [], |row| row.get::<_, i64>(0),
        ).map_err(db_error)?.max(0) as u64;
        totals.removed_sources = self.connection.query_row(
            "SELECT COUNT(*) FROM sources WHERE local_deleted_at IS NOT NULL",
            [], |row| row.get::<_, i64>(0),
        ).map_err(db_error)?.max(0) as u64;
        Ok(totals)
    }

    /// Every rendered clip whose file still exists and that has at least one
    /// succeeded, verified upload — the source-cleanup precondition.
    pub(crate) fn source_upload_gate(&self, source_id: i64)
        -> Result<(u64, u64), String> {
        self.connection.query_row(
            "SELECT COUNT(*), SUM(CASE WHEN u.state='succeeded' AND u.processed_at IS NOT NULL \
             AND u.video_id IS NOT NULL THEN 1 ELSE 0 END) \
             FROM clip_exports e LEFT JOIN youtube_uploads u ON u.export_id=e.id \
             WHERE e.status='completed' AND e.local_deleted_at IS NULL \
             AND e.job_id IN (SELECT id FROM jobs WHERE source_id=?1)",
            [source_id],
            |row| Ok((
                row.get::<_, i64>(0)?.max(0) as u64,
                row.get::<_, Option<i64>>(1)?.unwrap_or(0).max(0) as u64,
            )),
        ).map_err(db_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Database;
    use std::path::PathBuf;

    fn scratch_database() -> (Database, PathBuf) {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or_default();
        let directory = std::env::temp_dir().join(format!("bread-yt-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join("bread.sqlite3");
        let database = Database::open(&path).expect("migrated database");
        (database, directory)
    }

    fn seed_export(database: &Database) -> String {
        database.connection.execute(
            "INSERT INTO sources(path,name,duration_ms,size_bytes,modified_unix_ms) VALUES(?,?,?,?,?)",
            rusqlite::params!["C:/media/capture.mp4", "capture.mp4", 600_000i64, 1_000_000i64, 1i64],
        ).expect("source");
        let source_id: i64 = database.connection
            .query_row("SELECT id FROM sources WHERE path='C:/media/capture.mp4'", [], |row| row.get(0))
            .expect("source id");
        database.connection.execute(
            "INSERT INTO jobs(id,source_id,status,stage,analysis_version,config_json) VALUES(?,?,?,?,?,?)",
            rusqlite::params!["job-1", source_id, "completed", "completed", "0.5.0", "{}"],
        ).expect("job");
        database.connection.execute(
            "INSERT INTO clip_exports(id,batch_id,job_id,source_path,title,start_ms,end_ms,peak_ms,aspect,mode,crop_x,crop_y,output_path,status,stage,progress) \
             VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rusqlite::params!["export-1", "batch-1", "job-1", "C:/media/capture.mp4", "Clip",
                0i64, 30_000i64, 5_000i64, "vertical", "crop", 0.5, 0.5,
                "C:/Downloads/Bread Shorts/Capture/clip_001.mp4", "completed", "completed", 100i64],
        ).expect("export");
        "export-1".to_string()
    }

    #[test]
    fn upload_rows_round_trip_with_tags_and_category_in_the_right_columns() {
        let (mut database, directory) = scratch_database();
        let export_id = seed_export(&database);
        database.insert_youtube_upload(&NewYoutubeUpload {
            id: "yt-1",
            export_id: &export_id,
            source_id: Some(1),
            file_path: "C:/Downloads/Bread Shorts/Capture/clip_001.mp4",
            file_size_bytes: Some(5_650_352),
            title: "A real title",
            description: "Body",
            tags_json: "[\"elephant\",\"zoo\"]",
            category_id: "20",
            privacy: "unlisted",
            made_for_kids: Some(false),
            metadata_source: "local",
        }).expect("insert");
        let upload = database.youtube_upload_for_export(&export_id).expect("read").expect("row");
        assert_eq!(upload.tags, vec!["elephant".to_string(), "zoo".to_string()]);
        assert_eq!(upload.category_id, "20");
        assert_eq!(upload.privacy, "unlisted");
        assert_eq!(upload.made_for_kids, Some(false));
        assert_eq!(upload.state, "draft");
        assert_eq!(upload.file_size_bytes, Some(5_650_352));
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_second_upload_for_one_clip_is_refused_by_the_schema() {
        let (mut database, directory) = scratch_database();
        let export_id = seed_export(&database);
        fn entry<'a>(id: &'a str, export_id: &'a str) -> NewYoutubeUpload<'a> {
            NewYoutubeUpload {
                id,
                export_id,
                source_id: Some(1),
                file_path: "C:/clip.mp4",
                file_size_bytes: None,
                title: "Clip",
                description: "",
                tags_json: "[]",
                category_id: "22",
                privacy: "unlisted",
                made_for_kids: None,
                metadata_source: "local",
            }
        }
        database.insert_youtube_upload(&entry("yt-1", &export_id)).expect("first");
        assert!(database.insert_youtube_upload(&entry("yt-2", &export_id)).is_err());
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn restart_marks_unfinished_uploads_failed_but_keeps_the_resume_offset() {
        let (mut database, directory) = scratch_database();
        let export_id = seed_export(&database);
        database.insert_youtube_upload(&NewYoutubeUpload {
            id: "yt-1",
            export_id: &export_id,
            source_id: None,
            file_path: "C:/clip.mp4",
            file_size_bytes: None,
            title: "Clip",
            description: "",
            tags_json: "[]",
            category_id: "22",
            privacy: "unlisted",
            made_for_kids: None,
            metadata_source: "local",
        }).expect("insert");
        database.set_youtube_session("yt-1", "https://upload.example/session", 4_194_304).expect("session");
        let changed = database.fail_unfinished_youtube_uploads().expect("recovery");
        assert_eq!(changed, 1);
        let upload = database.youtube_upload("yt-1").expect("read").expect("row");
        assert_eq!(upload.state, "failed");
        assert_eq!(upload.error_code.as_deref(), Some("interrupted"));
        assert_eq!(upload.bytes_sent, 4_194_304);
        assert_eq!(upload.upload_url.as_deref(), Some("https://upload.example/session"));
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn removing_a_local_file_keeps_the_export_and_the_remote_record() {
        let (mut database, directory) = scratch_database();
        let export_id = seed_export(&database);
        database.insert_youtube_upload(&NewYoutubeUpload {
            id: "yt-1",
            export_id: &export_id,
            source_id: None,
            file_path: "C:/clip.mp4",
            file_size_bytes: None,
            title: "Clip",
            description: "",
            tags_json: "[]",
            category_id: "22",
            privacy: "unlisted",
            made_for_kids: None,
            metadata_source: "local",
        }).expect("insert");
        database.set_youtube_video("yt-1", "abc123", "https://www.youtube.com/watch?v=abc123", "chan-1")
            .expect("video");
        database.set_youtube_succeeded("yt-1").expect("succeeded");
        database.mark_local_deleted("yt-1", &export_id, 1024).expect("delete mark");
        let upload = database.youtube_upload("yt-1").expect("read").expect("row");
        assert!(upload.local_delete_verified);
        assert!(upload.local_deleted_at.is_some());
        assert_eq!(upload.video_url.as_deref(), Some("https://www.youtube.com/watch?v=abc123"));
        let export = database.export_record(&export_id).expect("export read").expect("export");
        assert_eq!(export.title, "Clip");
        assert_eq!(export.start_ms, 0);
        assert_eq!(export.end_ms, 30_000);
        let totals = database.youtube_storage_totals().expect("totals");
        assert_eq!(totals.removed_clips, 1);
        assert_eq!(totals.recovered_bytes, 1024);
        let _ = std::fs::remove_dir_all(directory);
    }
}
