//! URL media acquisition.
//!
//! The desktop host never downloads media itself and never builds an inference
//! about a website: it starts `worker/download_worker.py`, which uses the
//! optional yt-dlp package. yt-dlp is an extraction engine only; all highlight
//! detection and editing stays in Bread's own pipeline.
//!
//! A download is written into a Bread-owned staging folder, validated with
//! FFprobe, then promoted into the managed media folder with an atomic rename.
//! Only after a successful promotion is the source registered, so a cancelled
//! or failed download never appears in the library.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager};

use crate::workers::{spawn_line_reader, spawn_stderr_reader};
use crate::{inspect_media, logic, resolve_python, MediaInfo, AppState};

const PROBE_TIMEOUT: Duration = Duration::from_secs(60);
const DOWNLOAD_IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const DOWNLOAD_MAX_RUNTIME: Duration = Duration::from_secs(4 * 60 * 60);
const MAX_FILE_STEM: usize = 80;

pub struct ActiveDownload {
    pub job_id: String,
    stdin: ChildStdin,
    pid: u32,
    cancelling: Arc<AtomicBool>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeResult {
    pub url: String,
    pub title: String,
    pub uploader: Option<String>,
    pub extractor: Option<String>,
    pub duration_seconds: Option<f64>,
    pub thumbnail: Option<String>,
    pub webpage_url: Option<String>,
    pub formats: Vec<Value>,
    pub description_available: bool,
    pub already_imported: Option<crate::storage::DownloadRecord>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartDownloadRequest {
    pub url: String,
    pub height: Option<u64>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StartDownloadResult {
    pub job_id: String,
    pub url: String,
}

fn worker_path(app: &AppHandle) -> Result<PathBuf, String> {
    // `download_worker.py` is bundled next to the analysis worker, so an
    // installed build finds it in the resource folder.
    crate::resolve_download_worker(app)
}

fn worker_command(worker: &Path, args: &[String]) -> Result<Command, String> {
    let (python, python_args) = resolve_python()?;
    let mut command = Command::new(python);
    command.args(python_args)
        .arg(worker)
        .args(args)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .env("PYTHONDONTWRITEBYTECODE", "1");
    // yt-dlp must not load a user config or write caches outside staging.
    command.env("YTDLP_NO_PLUGINS", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    Ok(command)
}

/// Probe a URL for metadata only. Nothing is downloaded and nothing is stored.
pub fn probe(app: &AppHandle, state: &Arc<AppState>, url: &str) -> Result<ProbeResult, String> {
    let worker = worker_path(app)?;
    let job_id = format!("probe-{}", logic::new_job_id());
    let args = vec![
        "--mode".to_string(), "probe".to_string(),
        "--job-id".to_string(), job_id.clone(),
    ];
    let mut child = worker_command(&worker, &args)?
        .spawn()
        .map_err(|error| format!("Could not start the URL import worker: {error}"))?;
    {
        let mut stdin = child.stdin.take()
            .ok_or_else(|| "Could not open the URL import control channel.".to_string())?;
        let request = json!({ "url": url }).to_string();
        stdin.write_all(request.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|error| format!("Could not send the link to the URL import worker: {error}"))?;
    }
    let stdout = child.stdout.take()
        .ok_or_else(|| "Could not read the URL import worker output.".to_string())?;
    let stderr = child.stderr.take()
        .ok_or_else(|| "Could not read the URL import worker diagnostics.".to_string())?;
    let stderr_thread = spawn_stderr_reader(stderr);
    let (sender, receiver) = mpsc::sync_channel(8);
    spawn_line_reader(stdout, sender, "URL import worker");
    let deadline = Instant::now() + PROBE_TIMEOUT;
    let mut event: Option<Value> = None;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok(Ok(line)) = receiver.recv_timeout(remaining) else { break };
        if let Ok(value) = serde_json::from_slice::<Value>(&line) {
            if value.get("type").and_then(Value::as_str) == Some("metadata") {
                event = Some(value);
                break;
            }
            if value.get("type").and_then(Value::as_str) == Some("error") {
                event = Some(value);
                break;
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    drop(receiver);
    let diagnostics = stderr_thread.join().unwrap_or_default();
    let event = event.ok_or_else(|| {
        if diagnostics.trim().is_empty() {
            "The link could not be read in time. Check the address and try again.".to_string()
        } else {
            format!("The URL import worker stopped: {}", diagnostics.trim())
        }
    })?;
    if event.get("type").and_then(Value::as_str) == Some("error") {
        return Err(event.get("message").and_then(Value::as_str)
            .unwrap_or("That link could not be imported.").to_string());
    }
    let metadata = event.get("metadata").cloned().unwrap_or(Value::Null);
    let url = metadata.get("url").and_then(Value::as_str).unwrap_or(url).to_string();
    let already_imported = state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .download_by_url(&url)?;
    Ok(ProbeResult {
        title: metadata.get("title").and_then(Value::as_str).unwrap_or("Untitled video").to_string(),
        uploader: metadata.get("uploader").and_then(Value::as_str).map(str::to_string),
        extractor: metadata.get("extractor").and_then(Value::as_str).map(str::to_string),
        duration_seconds: metadata.get("duration_seconds").and_then(Value::as_f64),
        thumbnail: metadata.get("thumbnail").and_then(Value::as_str).map(str::to_string),
        webpage_url: metadata.get("webpage_url").and_then(Value::as_str).map(str::to_string),
        formats: metadata.get("formats").and_then(Value::as_array).cloned().unwrap_or_default(),
        description_available: metadata.get("description_available")
            .and_then(Value::as_bool).unwrap_or(false),
        already_imported,
        url,
    })
}

/// Start a managed download. Progress arrives on the `download-event` channel.
pub fn start(app: &AppHandle, state: &Arc<AppState>, request: StartDownloadRequest)
    -> Result<StartDownloadResult, String> {
    start_tracked(app, state, request, None)
}

/// Start a managed download and relay every worker event to `completion` as
/// well, so the automatic clipping pipeline can wait for the terminal event
/// instead of duplicating the yt-dlp orchestration.
pub fn start_tracked(app: &AppHandle, state: &Arc<AppState>, request: StartDownloadRequest,
                     completion: Option<mpsc::Sender<Value>>)
    -> Result<StartDownloadResult, String> {
    {
        let slot = state.download.lock().map_err(|_| "Download lock is unavailable.".to_string())?;
        if slot.is_some() {
            return Err("A URL download is already running. Wait for it to finish or cancel it.".into());
        }
    }
    let worker = worker_path(app)?;
    let job_id = format!("dl-{}", logic::new_job_id());
    let staging_root = state.data_dir.join("downloads");
    fs::create_dir_all(&staging_root)
        .map_err(|error| format!("Could not create the download staging folder: {error}"))?;
    let height = request.height.unwrap_or(0).min(4320);
    let args = vec![
        "--mode".to_string(), "download".to_string(),
        "--job-id".to_string(), job_id.clone(),
        "--staging-dir".to_string(), staging_root.to_string_lossy().to_string(),
        "--height".to_string(), height.to_string(),
    ];
    let mut child = worker_command(&worker, &args)?
        .spawn()
        .map_err(|error| format!("Could not start the URL download worker: {error}"))?;
    let mut stdin = child.stdin.take()
        .ok_or_else(|| "Could not open the download control channel.".to_string())?;
    let line = json!({ "url": request.url }).to_string();
    stdin.write_all(line.as_bytes())
        .and_then(|_| stdin.write_all(b"\n"))
        .and_then(|_| stdin.flush())
        .map_err(|error| format!("Could not start the download: {error}"))?;
    let stdout = child.stdout.take()
        .ok_or_else(|| "Could not read the download progress.".to_string())?;
    let stderr = child.stderr.take()
        .ok_or_else(|| "Could not read the download diagnostics.".to_string())?;
    let cancelling = Arc::new(AtomicBool::new(false));
    let pid = child.id();
    {
        let mut slot = state.download.lock().map_err(|_| "Download lock is unavailable.".to_string())?;
        if slot.is_some() {
            let _ = child.kill();
            return Err("Another URL download started before this one could run.".into());
        }
        *slot = Some(ActiveDownload {
            job_id: job_id.clone(),
            stdin,
            pid,
            cancelling: Arc::clone(&cancelling),
        });
    }
    let app_thread = app.clone();
    let state_thread = Arc::clone(state);
    let thread_job = job_id.clone();
    let worker_dir = worker.parent().map(Path::to_path_buf);
    thread::spawn(move || {
        monitor(app_thread, state_thread, thread_job, child, stdout, stderr, cancelling,
                worker_dir, staging_root, completion);
    });
    Ok(StartDownloadResult { job_id, url: request.url })
}

pub fn cancel(state: &Arc<AppState>, job_id: &str) -> Result<(), String> {
    let pid = {
        let mut slot = state.download.lock().map_err(|_| "Download lock is unavailable.".to_string())?;
        let active = slot.as_mut().ok_or_else(|| "This download is no longer running.".to_string())?;
        if active.job_id != job_id {
            return Err("This download is no longer running.".to_string());
        }
        active.cancelling.store(true, Ordering::SeqCst);
        serde_json::to_writer(&mut active.stdin, &json!({ "command": "cancel" }))
            .map_err(|error| format!("Could not cancel the download: {error}"))?;
        active.stdin.write_all(b"\n").and_then(|_| active.stdin.flush())
            .map_err(|error| format!("Could not cancel the download: {error}"))?;
        active.pid
    };
    let state_clone = Arc::clone(state);
    let job = job_id.to_string();
    thread::spawn(move || {
        thread::sleep(Duration::from_secs(8));
        let still_active = state_clone.download.lock().ok()
            .and_then(|slot| slot.as_ref().map(|active| active.job_id == job))
            .unwrap_or(false);
        if still_active {
            #[cfg(windows)]
            {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
                    .status();
            }
            #[cfg(not(windows))]
            {
                let _ = child_kill(pid);
            }
        }
    });
    Ok(())
}

#[cfg(not(windows))]
fn child_kill(pid: u32) -> std::io::Result<()> {
    Command::new("kill").arg("-9").arg(pid.to_string())
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().map(|_| ())
}

fn sanitize_stem(title: &str) -> String {
    let cleaned: String = title.chars()
        .map(|character| if character.is_control() || "<>:\"/\\|?*".contains(character) { ' ' } else { character })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|character: char| character == '.' || character == ' ' || character == '_');
    let stem: String = trimmed.chars().take(MAX_FILE_STEM).collect();
    let stem = stem.trim_matches(|character: char| character == '.' || character == ' ' || character == '_');
    let reserved = stem.split('.').next().unwrap_or("").to_ascii_uppercase();
    if stem.is_empty() {
        return "downloaded-video".to_string();
    }
    if matches!(reserved.as_str(), "CON" | "PRN" | "AUX" | "NUL"
        | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
        | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9") {
        return format!("{stem}-video");
    }
    stem.to_string()
}

fn unique_destination(dir: &Path, stem: &str, extension: &str) -> PathBuf {
    for index in 0..500 {
        let name = if index == 0 {
            format!("{stem}.{extension}")
        } else {
            format!("{stem} ({index}).{extension}")
        };
        let candidate = dir.join(name);
        if !candidate.exists() {
            return candidate;
        }
    }
    dir.join(format!("{stem}-{}.{extension}", std::process::id()))
}

/// Move the validated staged file into the managed media folder.
fn promote(state: &Arc<AppState>, job_id: &str, staged: &Path, title: &str) -> Result<PathBuf, String> {
    let media_dir = state.data_dir.join("media");
    fs::create_dir_all(&media_dir)
        .map_err(|error| format!("Could not create the Bread media folder: {error}"))?;
    let extension = staged.extension().and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|value| matches!(value.as_str(), "mp4" | "webm" | "mkv"))
        .unwrap_or_else(|| "mp4".to_string());
    let stem = format!("{}-{}", sanitize_stem(title),
                       job_id.chars().rev().take(8).collect::<String>().chars().rev().collect::<String>());
    let destination = unique_destination(&media_dir, &stem, &extension);
    // A same-volume rename is atomic; a cross-volume move falls back to a copy
    // to a temporary name, then a rename, so a partial file is never promoted.
    if fs::rename(staged, &destination).is_err() {
        let temporary = destination.with_extension("partial");
        fs::copy(staged, &temporary)
            .map_err(|error| format!("Could not move the downloaded video: {error}"))?;
        if let Err(error) = fs::rename(&temporary, &destination) {
            // Do not leave a partial copy behind in the library folder.
            let _ = fs::remove_file(&temporary);
            return Err(format!("Could not finalize the downloaded video: {error}"));
        }
        let _ = fs::remove_file(staged);
    }
    let metadata = fs::metadata(&destination)
        .map_err(|_| "The downloaded video disappeared after it was moved.".to_string())?;
    if metadata.len() == 0 {
        let _ = fs::remove_file(&destination);
        return Err("The downloaded video is empty.".into());
    }
    Ok(destination)
}

#[allow(clippy::too_many_arguments)]
fn monitor(app: AppHandle, state: Arc<AppState>, job_id: String, mut child: Child,
           stdout: impl Read + Send + 'static, stderr: impl Read + Send + 'static,
           cancelling: Arc<AtomicBool>, worker_dir: Option<PathBuf>, staging_root: PathBuf,
           completion: Option<mpsc::Sender<Value>>) {
    let _ = worker_dir;
    let forward = |event: Value| {
        let _ = app.emit("download-event", event.clone());
        if let Some(sender) = completion.as_ref() {
            let _ = sender.send(event);
        }
    };
    let (sender, receiver) = mpsc::sync_channel(64);
    spawn_line_reader(stdout, sender, "download worker");
    let stderr_thread = spawn_stderr_reader(stderr);

    let mut terminal = false;
    let mut failure: Option<String> = None;
    let mut result: Option<Value> = None;
    let deadline = Instant::now() + DOWNLOAD_MAX_RUNTIME;
    let mut last_activity = Instant::now();
    loop {
        let remaining = DOWNLOAD_IDLE_TIMEOUT.saturating_sub(last_activity.elapsed())
            .min(deadline.saturating_duration_since(Instant::now()));
        let output = match receiver.recv_timeout(remaining) {
            Ok(output) => output,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                failure = Some(if last_activity.elapsed() >= DOWNLOAD_IDLE_TIMEOUT {
                    "The download stopped responding. Check the connection and try again.".to_string()
                } else {
                    "The download exceeded the four hour time limit.".to_string()
                });
                let _ = child.kill();
                break;
            }
        };
        let Ok(line) = output else {
            failure = Some("Could not read the download progress.".to_string());
            let _ = child.kill();
            break;
        };
        let Ok(event) = serde_json::from_slice::<Value>(&line) else { continue };
        last_activity = Instant::now();
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
        match kind {
            "complete" => {
                result = event.get("result").cloned();
                terminal = true;
                break;
            }
            "error" => {
                failure = Some(event.get("message").and_then(Value::as_str)
                    .unwrap_or("The download could not be completed.").to_string());
                terminal = true;
                break;
            }
            "cancelled" => {
                terminal = true;
                break;
            }
            _ => forward(event),
        }
    }
    drop(receiver);
    let _ = child.wait();
    let diagnostics = stderr_thread.join().unwrap_or_default();
    let was_cancelled = cancelling.load(Ordering::SeqCst);

    if let Some(result) = result {
        let staged = result.get("path").and_then(Value::as_str).unwrap_or_default();
        let title = result.get("title").and_then(Value::as_str).unwrap_or("Downloaded video");
        let finished: Result<(MediaInfo, i64), String> = (|| {
            let destination = promote(&state, &job_id, Path::new(staged), title)?;
            let registered: Result<(MediaInfo, i64), String> = (|| {
                let media = inspect_media(&destination.to_string_lossy())?;
                app.asset_protocol_scope().allow_file(&media.path)
                    .map_err(|error| format!("The preview could not access this recording: {error}"))?;
                let source_id = state.database.lock()
                    .map_err(|_| "Database lock is unavailable.".to_string())?
                    .register_source(&media)?;
                Ok((media, source_id))
            })();
            match registered {
                Ok((media, source_id)) => {
                    // Provenance is best-effort: a failure here must not lose a
                    // successfully imported recording.
                    let _ = state.database.lock()
                        .map(|mut database| database.record_download(source_id, &result));
                    Ok((media, source_id))
                }
                Err(message) => {
                    // The file was already promoted out of staging, so a failed
                    // registration must not leave an orphan in the library.
                    let _ = fs::remove_file(&destination);
                    Err(message)
                }
            }
        })();
        match finished {
            Ok((media, source_id)) => {
                forward(json!({
                    "job_id": job_id, "type": "imported", "progress": 100,
                    "title": title, "media": media, "sourceId": source_id,
                }));
            }
            Err(message) => {
                failure = Some(message);
            }
        }
    }

    if let Some(message) = failure {
        if !was_cancelled {
            let detail = if diagnostics.trim().is_empty() { String::new() }
                else { format!(" ({})", diagnostics.trim().chars().take(300).collect::<String>()) };
            forward(json!({
                "job_id": job_id, "type": "error",
                "message": format!("{message}{detail}"),
            }));
        }
    }
    if !terminal || was_cancelled {
        forward(json!({
            "job_id": job_id, "type": "cancelled",
            "message": "The download was cancelled.",
        }));
    }
    let staging = staging_root.join(&job_id);
    let _ = fs::remove_dir_all(staging);
    if let Ok(mut slot) = state.download.lock() {
        if slot.as_ref().is_some_and(|active| active.job_id == job_id) {
            *slot = None;
        }
    }
}
