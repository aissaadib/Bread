//! The one-action URL → clips pipeline.
//!
//! This module only sequences the pieces Bread already has: the yt-dlp download
//! worker, the ClipsAI analysis worker and the short-form export worker. It
//! never downloads with its own code, never transcribes and never renders with
//! its own FFmpeg call. Each stage reports through the existing worker event
//! channels, which are forwarded here and re-emitted as one `auto-event`
//! stream so the desktop UI can follow a single job from link to files.
//!
//! Everything is persisted in `auto_jobs`; clip rows stay in `clip_exports`, so
//! a failed clip can be retried without downloading or transcribing again.

use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::Instant,
};

use tauri::{AppHandle, Emitter, Manager};

use crate::{download, exports, logic, AppState, MediaInfo};

/// Preferred download ceiling. Picking the best stream at or below this keeps
/// 1080p sources without pulling 4K files for a 9:16 crop.
const PREFERRED_HEIGHT: u64 = 1080;
const MAX_URL_LENGTH: usize = 2048;
const STAGE_THROTTLE_MS: u128 = 300;

pub struct ActiveAuto {
    pub id: String,
    stage: Mutex<String>,
    last_tick: Mutex<Option<Instant>>,
    download_job: Mutex<Option<String>>,
    analysis_job: Mutex<Option<String>>,
    export_batch: Mutex<Option<String>>,
    pub cancelled: AtomicBool,
    title: Mutex<Option<String>>,
    candidates: AtomicUsize,
    rendered: AtomicUsize,
    failed: AtomicUsize,
}

enum Failure {
    Cancelled,
    Failed(String),
}

impl ActiveAuto {
    fn new(id: String) -> Self {
        Self {
            id,
            stage: Mutex::new("validating".to_string()),
            last_tick: Mutex::new(None),
            download_job: Mutex::new(None),
            analysis_job: Mutex::new(None),
            export_batch: Mutex::new(None),
            cancelled: AtomicBool::new(false),
            title: Mutex::new(None),
            candidates: AtomicUsize::new(0),
            rendered: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
        }
    }
}

pub fn start(app: &AppHandle, state: &Arc<AppState>, url: &str) -> Result<Value, String> {
    let url = url.trim().to_string();
    if url.is_empty() {
        return Err("Paste a video link first.".into());
    }
    if url.len() > MAX_URL_LENGTH {
        return Err("That link is too long to import.".into());
    }
    let lowered = url.to_ascii_lowercase();
    if !(lowered.starts_with("http://") || lowered.starts_with("https://")) {
        return Err("Paste a link that starts with http:// or https://.".into());
    }

    let pipeline = Arc::new(ActiveAuto::new(format!("auto-{}", logic::new_job_id())));
    {
        let mut slot = state
            .auto
            .lock()
            .map_err(|_| "Automatic clipping lock is unavailable.".to_string())?;
        if slot.is_some() {
            return Err("Bread is already working on a video. Wait for it to finish or cancel it.".into());
        }
        *slot = Some(Arc::clone(&pipeline));
    }
    state
        .database
        .lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .auto_job_start(&pipeline.id, &url)?;

    let app_thread = app.clone();
    let state_thread = Arc::clone(state);
    let pipeline_thread = Arc::clone(&pipeline);
    thread::spawn(move || run(app_thread, state_thread, pipeline_thread, url));
    Ok(json!({ "pipelineId": pipeline.id.clone(), "status": "running" }))
}

pub fn cancel(state: &Arc<AppState>) -> Result<(), String> {
    let pipeline = {
        let slot = state
            .auto
            .lock()
            .map_err(|_| "Automatic clipping lock is unavailable.".to_string())?;
        slot.as_ref()
            .cloned()
            .ok_or_else(|| "No automatic clipping job is running.".to_string())?
    };
    pipeline.cancelled.store(true, Ordering::SeqCst);
    let download_id = pipeline.download_job.lock().ok().and_then(|value| value.clone());
    if let Some(id) = download_id {
        let _ = download::cancel(state, &id);
    }
    let analysis_id = pipeline.analysis_job.lock().ok().and_then(|value| value.clone());
    if let Some(id) = analysis_id {
        let _ = crate::cancel_analysis_job(state, &id);
    }
    let batch = pipeline.export_batch.lock().ok().and_then(|value| value.clone());
    if let Some(id) = batch {
        let _ = exports::cancel(state, &id);
    }
    Ok(())
}

pub fn open_folder(state: &Arc<AppState>, pipeline_id: &str) -> Result<(), String> {
    let dir = state
        .database
        .lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .auto_output_dir(pipeline_id)?
        .filter(|path| !path.is_empty())
        .ok_or_else(|| "This job has not written any clips yet.".to_string())?;
    if !Path::new(&dir).is_dir() {
        return Err("The output folder is no longer at its saved location.".to_string());
    }
    #[cfg(windows)]
    let mut command = {
        let mut command = Command::new("explorer");
        command.arg(&dir);
        command
    };
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("open");
        command.arg(&dir);
        command
    };
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let mut command = {
        let mut command = Command::new("xdg-open");
        command.arg(&dir);
        command
    };
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not open the output folder: {error}"))
}

fn run(app: AppHandle, state: Arc<AppState>, pipeline: Arc<ActiveAuto>, url: String) {
    let outcome = execute(&app, &state, &pipeline, &url);
    match outcome {
        Ok(result) => {
            let message = result
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Your clips are ready.")
                .to_string();
            finish(&app, &state, &pipeline, "completed", &message, None, Some(result));
        }
        Err(Failure::Cancelled) => finish(
            &app,
            &state,
            &pipeline,
            "cancelled",
            "The job was cancelled. Clips that were already rendered were kept.",
            None,
            None,
        ),
        Err(Failure::Failed(message)) => {
            finish(&app, &state, &pipeline, "failed", &message, Some(&message), None)
        }
    }
    if let Ok(mut slot) = state.auto.lock() {
        if slot.as_ref().is_some_and(|active| active.id == pipeline.id) {
            *slot = None;
        }
    }
}

fn execute(
    app: &AppHandle,
    state: &Arc<AppState>,
    pipeline: &ActiveAuto,
    url: &str,
) -> Result<Value, Failure> {
    let mut notes: Vec<String> = Vec::new();
    check_cancel(pipeline)?;

    stage(app, state, pipeline, "validating", 1, "Validating the link…");

    // yt-dlp metadata probe. It validates the URL, refuses playlists, live
    // streams and private videos, and returns the title used for the folder.
    stage(app, state, pipeline, "fetching_info", 4, "Fetching video information…");
    let probe = download::probe(app, state, url).map_err(Failure::Failed)?;
    check_cancel(pipeline)?;
    if let Ok(mut title) = pipeline.title.lock() {
        *title = Some(probe.title.clone());
    }
    if let Ok(mut database) = state.database.lock() {
        let _ = database.auto_job_title(&pipeline.id, &probe.url, &probe.title);
    }
    stage(
        app,
        state,
        pipeline,
        "fetching_info",
        6,
        &format!("Found “{}”.", probe.title),
    );

    let mut title = probe.title.clone();
    let mut media: Option<MediaInfo> = None;
    let mut source_path: Option<String> = None;

    // The same canonical link already imported earlier is reused instead of
    // downloading the video a second time.
    if let Some(existing) = probe.already_imported.as_ref() {
        if let Some(previous_title) = existing.title.as_ref().filter(|value| !value.trim().is_empty()) {
            title = previous_title.clone();
        }
        let cached = state
            .database
            .lock()
            .map_err(|_| Failure::Failed("Database lock is unavailable.".into()))?
            .source_path_by_id(existing.source_id)
            .map_err(Failure::Failed)?;
        if let Some(path) = cached.filter(|path| Path::new(path).is_file()) {
            let _ = app.asset_protocol_scope().allow_file(&path);
            let inspected = crate::inspect_media(&path).map_err(Failure::Failed)?;
            source_path = Some(path);
            media = Some(inspected);
            notes.push("Reused the copy of this video Bread downloaded earlier.".to_string());
            if let Ok(mut stored) = pipeline.title.lock() {
                *stored = Some(title.clone());
            }
            emit(
                app,
                pipeline,
                json!({ "type": "notice", "message": "Reusing the video downloaded earlier." }),
            );
        }
    }

    if source_path.is_none() {
        stage(app, state, pipeline, "downloading", 8, "Downloading the video…");
        let height = choose_height(&probe.formats);
        let (sender, receiver) = mpsc::channel();
        let started = download::start_tracked(
            app,
            state,
            download::StartDownloadRequest { url: probe.url.clone(), height },
            Some(sender),
        )
        .map_err(Failure::Failed)?;
        if let Ok(mut slot) = pipeline.download_job.lock() {
            *slot = Some(started.job_id.clone());
        }
        let terminal = pump(receiver, &["imported", "error", "cancelled"], |event| {
            relay_download(app, state, pipeline, event);
        });
        if let Ok(mut slot) = pipeline.download_job.lock() {
            *slot = None;
        }
        let terminal = terminal.ok_or_else(|| {
            Failure::Failed("The download stopped before it finished.".to_string())
        })?;
        match terminal.get("type").and_then(Value::as_str).unwrap_or_default() {
            "imported" => {
                let media_value = terminal
                    .get("media")
                    .cloned()
                    .ok_or_else(|| Failure::Failed("The downloaded video could not be registered.".into()))?;
                let inspected: MediaInfo = serde_json::from_value(media_value)
                    .map_err(|error| Failure::Failed(format!("The downloaded video could not be read: {error}")))?;
                if let Some(downloaded_title) = terminal
                    .get("title")
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                {
                    title = downloaded_title.to_string();
                    if let Ok(mut stored) = pipeline.title.lock() {
                        *stored = Some(title.clone());
                    }
                }
                source_path = Some(inspected.path.clone());
                media = Some(inspected);
            }
            "cancelled" => return Err(Failure::Cancelled),
            _ => {
                return Err(Failure::Failed(terminal_message(&terminal, "The video could not be downloaded.")));
            }
        }
    }

    check_cancel(pipeline)?;
    let path = source_path
        .clone()
        .ok_or_else(|| Failure::Failed("The video is not available on this device.".into()))?;

    let source_id = state
        .database
        .lock()
        .map_err(|_| Failure::Failed("Database lock is unavailable.".into()))?
        .source_id(&path)
        .map_err(Failure::Failed)?
        .ok_or_else(|| Failure::Failed("The video could not be registered in the library.".into()))?;

    // ClipsAI: FFmpeg audio extraction, Faster-Whisper transcription, sentence
    // embeddings and TextTiling segmentation all run inside the existing
    // analysis worker. Preview MP4s are skipped here because the reel renderer
    // below is the real output.
    stage(app, state, pipeline, "transcribing", 45, "Transcribing the audio locally…");
    let (sender, receiver) = mpsc::channel();
    let job_id = crate::start_analysis_tracked(app, state, &path, false, Some(sender))
        .map_err(Failure::Failed)?;
    if let Ok(mut slot) = pipeline.analysis_job.lock() {
        *slot = Some(job_id.clone());
    }
    let terminal = pump(receiver, &["complete", "error", "cancelled"], |event| {
        relay_analysis(app, state, pipeline, event);
    });
    if let Ok(mut slot) = pipeline.analysis_job.lock() {
        *slot = None;
    }
    let terminal = terminal.ok_or_else(|| {
        Failure::Failed("The analysis stopped before it finished.".to_string())
    })?;
    match terminal.get("type").and_then(Value::as_str).unwrap_or_default() {
        "complete" => {}
        "cancelled" => return Err(Failure::Cancelled),
        _ => return Err(Failure::Failed(terminal_message(&terminal, "The analysis failed."))),
    }
    check_cancel(pipeline)?;

    let candidates = state
        .database
        .lock()
        .map_err(|_| Failure::Failed("Database lock is unavailable.".into()))?
        .candidates(&job_id)
        .map_err(Failure::Failed)?;
    pipeline.candidates.store(candidates.len(), Ordering::SeqCst);

    let media = media.unwrap_or_else(|| crate::inspect_media(&path).unwrap_or_else(|_| MediaInfo {
        path: path.clone(),
        name: title.clone(),
        duration_seconds: 0.0,
        size_bytes: 0,
        width: None,
        height: None,
        display_width: None,
        display_height: None,
        rotation: 0,
        frame_rate: None,
        video_codec: None,
        audio_codec: None,
        audio_tracks: 0,
    }));

    if candidates.is_empty() {
        if let Ok(mut database) = state.database.lock() {
            let _ = database.auto_job_source(&pipeline.id, source_id, &job_id, "");
        }
        let message = "ClipsAI found no usable speech segments in this video, so no clips were created.";
        stage(app, state, pipeline, "completed", 100, message);
        return Ok(result_json(
            pipeline,
            &title,
            &probe.url,
            &path,
            &job_id,
            None,
            &media,
            Vec::new(),
            0,
            0,
            &notes,
            message,
        ));
    }

    let output_dir = crate::auto_export_dir(app, &title).map_err(Failure::Failed)?;
    let output_dir_text = output_dir.to_string_lossy().to_string();
    if let Ok(mut database) = state.database.lock() {
        let _ = database.auto_job_source(&pipeline.id, source_id, &job_id, &output_dir_text);
    }

    let items = candidates
        .iter()
        .map(|candidate| exports::ExportItemRequest {
            candidate_id: Some(candidate.id),
            peak_ms: candidate.peak_ms,
            start_ms: candidate.start_ms,
            end_ms: candidate.end_ms,
            title: candidate.title.clone(),
        })
        .collect::<Vec<_>>();
    stage(
        app,
        state,
        pipeline,
        "rendering",
        86,
        &format!(
            "Rendering {} clip{}…",
            items.len(),
            if items.len() == 1 { "" } else { "s" }
        ),
    );

    let request = exports::ExportRequest {
        job_id: job_id.clone(),
        aspect: "vertical".to_string(),
        mode: "crop".to_string(),
        crop_x: 0.5,
        crop_y: 0.5,
        // Automatic Reels ship with burned-in captions and Smart Reframe on:
        // that is the whole point of the one-click pipeline.
        captions: true,
        crf: 21,
        output_dir: output_dir_text.clone(),
        caption_style: "bold".to_string(),
        smart_reframe: true,
        max_duration_seconds: 60.0,
        items,
    };
    let (sender, receiver) = mpsc::channel();
    let batch = exports::start_tracked(app, state, request, Some(sender)).map_err(Failure::Failed)?;
    if let Ok(mut slot) = pipeline.export_batch.lock() {
        *slot = Some(batch.batch_id.clone());
    }
    if let Ok(mut database) = state.database.lock() {
        let _ = database.auto_job_batch(&pipeline.id, &batch.batch_id);
    }
    let terminal = pump(receiver, &["batch_completed", "error"], |event| {
        relay_export(app, state, pipeline, event);
    });
    if let Ok(mut slot) = pipeline.export_batch.lock() {
        *slot = None;
    }
    if pipeline.cancelled.load(Ordering::SeqCst) {
        return Err(Failure::Cancelled);
    }
    let batch_error = match terminal.as_ref().and_then(|event| event.get("type")).and_then(Value::as_str) {
        Some("error") => terminal
            .as_ref()
            .map(|event| terminal_message(event, "Rendering the clips failed.")),
        _ => None,
    };

    stage(app, state, pipeline, "saving", 97, "Checking the rendered files…");

    let records = state
        .database
        .lock()
        .map_err(|_| Failure::Failed("Database lock is unavailable.".into()))?
        .exports_for_batch(&batch.batch_id)
        .map_err(Failure::Failed)?;

    let mut clips = Vec::with_capacity(records.len());
    let mut created = 0usize;
    let mut failed = 0usize;
    for record in records {
        let mut status = record.status.clone();
        let mut error_message = record.error_message.clone();
        let mut output_path = record.output_path.clone();
        if status == "completed" {
            let exists = output_path
                .as_deref()
                .map(Path::new)
                .map(|path| path.is_file() && fs::metadata(path).map(|meta| meta.len() > 0).unwrap_or(false))
                .unwrap_or(false);
            if !exists {
                status = "failed".to_string();
                error_message = Some("The rendered file is missing from the output folder.".to_string());
                output_path = None;
                if let Ok(mut database) = state.database.lock() {
                    let _ = database.fail_export(&record.id, "The rendered file is missing from the output folder.");
                }
            }
        }
        if status == "completed" {
            created += 1;
        } else {
            failed += 1;
        }
        let framing_mode = record.framing_mode.clone();
        let fallback_reason = record
            .render_summary
            .get("fallbackReason")
            .cloned()
            .unwrap_or(Value::Null);
        let trimmed_at_limit = record
            .render_summary
            .get("trimmedAtLimit")
            .cloned()
            .unwrap_or(Value::Null);
        clips.push(json!({
            "exportId": record.id,
            "candidateId": record.candidate_id,
            "title": record.title,
            "startMs": record.start_ms,
            "endMs": record.end_ms,
            "peakMs": record.peak_ms,
            "outputPath": output_path,
            "status": status,
            "errorMessage": error_message,
            "framingMode": framing_mode,
            "framingFaces": record.framing_faces,
            "captionsRendered": record.captions_rendered,
            "finalDurationMs": record.final_duration_ms,
            "fallbackReason": fallback_reason,
            "trimmedAtLimit": trimmed_at_limit,
        }));
    }
    pipeline.rendered.store(created, Ordering::SeqCst);
    pipeline.failed.store(failed, Ordering::SeqCst);

    let message = if let Some(error) = batch_error {
        if created == 0 {
            return Err(Failure::Failed(error));
        }
        format!("{created} clips saved. The renderer stopped: {error}")
    } else if failed == 0 {
        format!("{created} clips saved to {output_dir_text}")
    } else if created == 0 {
        format!("None of the {failed} clips could be rendered. Retry them from the results.")
    } else {
        format!("{created} clips saved, {failed} could not be rendered. Retry the failed clips.")
    };

    stage(app, state, pipeline, "completed", 100, &message);
    Ok(result_json(
        pipeline,
        &title,
        &probe.url,
        &path,
        &job_id,
        Some(&output_dir_text),
        &media,
        clips,
        created,
        failed,
        &notes,
        &message,
    ))
}

#[allow(clippy::too_many_arguments)]
fn result_json(
    pipeline: &ActiveAuto,
    title: &str,
    url: &str,
    source_path: &str,
    job_id: &str,
    output_dir: Option<&str>,
    media: &MediaInfo,
    clips: Vec<Value>,
    created: usize,
    failed: usize,
    notes: &[String],
    message: &str,
) -> Value {
    json!({
        "pipelineId": pipeline.id.as_str(),
        "title": title,
        "url": url,
        "sourcePath": source_path,
        "jobId": job_id,
        "outputDir": output_dir,
        "media": media,
        "clips": clips,
        "created": created,
        "failed": failed,
        "notes": notes,
        "message": message,
    })
}

fn check_cancel(pipeline: &ActiveAuto) -> Result<(), Failure> {
    if pipeline.cancelled.load(Ordering::SeqCst) {
        Err(Failure::Cancelled)
    } else {
        Ok(())
    }
}

fn terminal_message(event: &Value, fallback: &str) -> String {
    event
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.trim().is_empty())
        .unwrap_or(fallback)
        .to_string()
}

/// Read worker events until one of `terminals` arrives.
///
/// The worker channels close when the monitor thread ends, so a `None` result
/// means the worker died without a terminal event; the caller reports that as
/// a failure instead of hanging.
fn pump(
    receiver: mpsc::Receiver<Value>,
    terminals: &[&str],
    mut on_event: impl FnMut(&Value),
) -> Option<Value> {
    for event in receiver {
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
        if terminals.contains(&kind) {
            return Some(event);
        }
        on_event(&event);
    }
    None
}

fn stage(app: &AppHandle, state: &Arc<AppState>, pipeline: &ActiveAuto, stage: &str,
         progress: u8, message: &str) {
    let changed = pipeline
        .stage
        .lock()
        .map(|current| current.as_str() != stage)
        .unwrap_or(true);
    if !changed {
        // Progress-only refreshes are throttled so the SQLite writer and the
        // webview are not flooded by yt-dlp's per-chunk progress hooks.
        let mut tick = match pipeline.last_tick.lock() {
            Ok(tick) => tick,
            Err(_) => return,
        };
        if tick.is_some_and(|last| last.elapsed().as_millis() < STAGE_THROTTLE_MS) {
            return;
        }
        *tick = Some(Instant::now());
    } else {
        if let Ok(mut current) = pipeline.stage.lock() {
            *current = stage.to_string();
        }
        if let Ok(mut tick) = pipeline.last_tick.lock() {
            *tick = Some(Instant::now());
        }
    }
    if let Ok(mut database) = state.database.lock() {
        let _ = database.auto_job_stage(&pipeline.id, stage, progress, message);
    }
    emit(
        app,
        pipeline,
        json!({
            "type": "stage",
            "stage": stage,
            "progress": progress,
            "message": message,
        }),
    );
}

fn emit(app: &AppHandle, pipeline: &ActiveAuto, mut event: Value) {
    if let Some(object) = event.as_object_mut() {
        object.insert("pipelineId".to_string(), json!(pipeline.id.as_str()));
        if let Ok(title) = pipeline.title.lock() {
            if let Some(title) = title.as_ref() {
                object.entry("title".to_string()).or_insert_with(|| json!(title));
            }
        }
        object.insert("candidates".to_string(), json!(pipeline.candidates.load(Ordering::SeqCst)));
        object.insert("rendered".to_string(), json!(pipeline.rendered.load(Ordering::SeqCst)));
        object.insert("failed".to_string(), json!(pipeline.failed.load(Ordering::SeqCst)));
        object.insert(
            "cancelling".to_string(),
            json!(pipeline.cancelled.load(Ordering::SeqCst)),
        );
    }
    let _ = app.emit("auto-event", event);
}

fn finish(app: &AppHandle, state: &Arc<AppState>, pipeline: &ActiveAuto, status: &str,
          message: &str, error: Option<&str>, result: Option<Value>) {
    if let Ok(mut database) = state.database.lock() {
        let _ = database.auto_job_finish(&pipeline.id, status, message, error);
    }
    let kind = match status {
        "completed" => "completed",
        "cancelled" => "cancelled",
        _ => "error",
    };
    let mut event = json!({
        "type": kind,
        "status": status,
        "stage": status,
        "message": message,
        "cancelled": pipeline.cancelled.load(Ordering::SeqCst),
    });
    if let Some(result) = result {
        event["result"] = result;
    }
    emit(app, pipeline, event);
}

fn relay_download(app: &AppHandle, state: &Arc<AppState>, pipeline: &ActiveAuto, event: &Value) {
    let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
    if kind != "progress" && kind != "stage" {
        return;
    }
    let worker_stage = event.get("stage").and_then(Value::as_str).unwrap_or("downloading");
    let label = match worker_stage {
        "starting" => "Preparing the download…",
        "merging" => "Combining video and audio…",
        "validating" => "Checking the downloaded file…",
        _ => "Downloading the video…",
    };
    let fraction = event
        .get("progress")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let progress = (8.0 + fraction / 100.0 * 32.0).round() as u8;
    stage(app, state, pipeline, "downloading", progress, label);
}

fn relay_analysis(app: &AppHandle, state: &Arc<AppState>, pipeline: &ActiveAuto, event: &Value) {
    let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
    if kind == "candidate" {
        pipeline.candidates.fetch_add(1, Ordering::SeqCst);
        emit(app, pipeline, json!({ "type": "counts" }));
        return;
    }
    if kind != "progress" && kind != "stage" {
        return;
    }
    let worker_stage = event.get("stage").and_then(Value::as_str).unwrap_or("transcribing");
    let (ui_stage, label) = match worker_stage {
        "inspecting" => ("transcribing", "Checking the video…"),
        "extracting_audio" => ("transcribing", "Extracting the audio track…"),
        "transcribing" => ("transcribing", "Transcribing speech locally…"),
        "segmenting" => ("analyzing", "Splitting the transcript into sentences…"),
        "finding_topics" => ("analyzing", "Finding topic boundaries with ClipsAI…"),
        "selecting_clips" => ("finding_clips", "Choosing the strongest topic clips…"),
        _ => ("analyzing", "Analysing with ClipsAI…"),
    };
    let fraction = event
        .get("progress")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(0.0, 100.0);
    let progress = (45.0 + fraction / 100.0 * 40.0).round() as u8;
    stage(app, state, pipeline, ui_stage, progress, label);
}

fn relay_export(app: &AppHandle, state: &Arc<AppState>, pipeline: &ActiveAuto, event: &Value) {
    let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "batch_started" => {
            stage(app, state, pipeline, "rendering", 86, "Rendering clips…");
        }
        "item_started" | "item_progress" | "item_stage" => {
            let overall = event
                .get("overallProgress")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                .clamp(0.0, 100.0);
            let progress = (86.0 + overall / 100.0 * 10.0).round() as u8;
            stage(app, state, pipeline, "rendering", progress, "Rendering clips…");
        }
        "item_completed" => {
            pipeline.rendered.fetch_add(1, Ordering::SeqCst);
            emit(app, pipeline, json!({ "type": "counts" }));
        }
        "item_failed" => {
            pipeline.failed.fetch_add(1, Ordering::SeqCst);
            emit(app, pipeline, json!({ "type": "counts" }));
        }
        _ => {}
    }
}

/// Highest available stream at or below the preferred height, else the smallest
/// one above it. yt-dlp merges video and audio for the chosen height.
fn choose_height(formats: &[Value]) -> Option<u64> {
    let mut heights = formats
        .iter()
        .filter_map(|format| format.get("height").and_then(Value::as_u64))
        .filter(|height| *height > 0)
        .collect::<Vec<_>>();
    heights.sort_unstable();
    heights.dedup();
    if let Some(preferred) = heights.iter().copied().filter(|height| *height <= PREFERRED_HEIGHT).max() {
        return Some(preferred);
    }
    heights.first().copied()
}
