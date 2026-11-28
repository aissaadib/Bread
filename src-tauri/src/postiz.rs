//! Postiz publishing through its documented public API.
//!
//! Postiz is AGPL-3.0. No Postiz source is copied or embedded here: every call
//! goes through `worker/postiz_client.py`, an independent HTTP client of
//! `https://docs.postiz.com/public-api`. The API key is read from Windows
//! Credential Manager (`Bread/Postiz`) and handed to that process on stdin, so
//! it never appears in an argument, a setting, a log or the webview.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};
use tauri::AppHandle;

use crate::workers::{spawn_line_reader, spawn_stderr_reader};
use crate::{credentials, resolve_python, storage::NewPublication, AppState};

const CALL_TIMEOUT: Duration = Duration::from_secs(200);
const BASE_URL_SETTING: &str = "postiz.base_url";
static PUBLICATION_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PostizState {
    pub base_url: String,
    pub has_key: bool,
    pub configured: bool,
    pub organization: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublishRequest {
    pub export_id: String,
    pub channel_id: String,
    pub channel_name: Option<String>,
    pub provider_identifier: String,
    pub mode: String,
    pub date: Option<String>,
    pub caption: String,
}

fn client_path(app: &AppHandle) -> Result<PathBuf, String> {
    // `postiz_client.py` ships in the resource folder next to the analysis
    // worker, so an installed build never depends on a build-machine path.
    crate::resolve_postiz_client(app)
}

fn normalize_base_for_display(value: &str) -> String {
    value.trim().trim_end_matches('/').to_string()
}

/// A failed Postiz request: the API error code when Postiz answered, plus a
/// message that is safe to show the user.
struct PostizFailure {
    code: Option<String>,
    message: String,
}

impl PostizFailure {
    fn plain(message: impl Into<String>) -> Self {
        Self { code: None, message: message.into() }
    }
}

/// Run one Postiz request and return its payload. The key travels on stdin.
fn call_detailed(app: &AppHandle, action: &str, base_url: &str, key: &str, params: Value)
    -> Result<Value, PostizFailure> {
    let client = client_path(app).map_err(PostizFailure::plain)?;
    let (python, python_args) = resolve_python().map_err(PostizFailure::plain)?;
    let mut command = Command::new(python);
    command.args(python_args)
        .arg(&client)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .env("PYTHONDONTWRITEBYTECODE", "1");
    if let Some(directory) = client.parent() {
        command.current_dir(directory);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn()
        .map_err(|error| PostizFailure::plain(format!("Could not start the Postiz client: {error}")))?;
    {
        let mut stdin = child.stdin.take()
            .ok_or_else(|| PostizFailure::plain("Could not open the Postiz control channel."))?;
        let request = json!({
            "action": action,
            "base_url": base_url,
            "api_key": key,
            "params": params,
        }).to_string();
        stdin.write_all(request.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|error| PostizFailure::plain(format!("Could not send the Postiz request: {error}")))?;
    }
    let stdout = child.stdout.take()
        .ok_or_else(|| PostizFailure::plain("Could not read the Postiz response."))?;
    let stderr = child.stderr.take()
        .ok_or_else(|| PostizFailure::plain("Could not read the Postiz diagnostics."))?;
    let stderr_thread = spawn_stderr_reader(stderr);
    let (sender, receiver) = mpsc::sync_channel(4);
    spawn_line_reader(stdout, sender, "Postiz client");
    let deadline = Instant::now() + CALL_TIMEOUT;
    let mut response: Option<Value> = None;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok(Ok(line)) = receiver.recv_timeout(remaining) else { break };
        if let Ok(value) = serde_json::from_slice::<Value>(&line) {
            response = Some(value);
            break;
        }
    }
    if response.is_none() {
        // The client is still waiting on its HTTP request. Waiting on it now
        // would block this command forever, so end it first.
        let _ = child.kill();
    }
    let _ = child.wait();
    drop(receiver);
    let diagnostics = stderr_thread.join().unwrap_or_default();
    let response = response.ok_or_else(|| {
        if diagnostics.trim().is_empty() {
            PostizFailure::plain("The Postiz client did not answer. Check the server address and connection.")
        } else {
            PostizFailure::plain(format!("The Postiz client stopped: {}", diagnostics.trim().chars().take(300).collect::<String>()))
        }
    })?;
    if response.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(PostizFailure {
            code: response.get("code").and_then(Value::as_str).map(str::to_string),
            message: response.get("message").and_then(Value::as_str)
                .unwrap_or("Postiz rejected the request.").to_string(),
        });
    }
    Ok(response)
}

/// Run one Postiz request, keeping only the message. Callers that need the
/// API error code use [`call_detailed`].
fn call(app: &AppHandle, action: &str, base_url: &str, key: &str, params: Value) -> Result<Value, String> {
    call_detailed(app, action, base_url, key, params).map_err(|failure| failure.message)
}

fn stored_base_url(state: &Arc<AppState>) -> Result<String, String> {
    Ok(state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .setting(BASE_URL_SETTING)?
        .unwrap_or_default())
}

fn api_key() -> Result<String, String> {
    credentials::load_postiz_key()?
        .ok_or_else(|| "Connect Postiz first: save an API key in the Postiz panel.".to_string())
}

pub fn state_snapshot(state: &Arc<AppState>) -> Result<PostizState, String> {
    let base_url = stored_base_url(state)?;
    let has_key = credentials::has_postiz_key();
    Ok(PostizState {
        configured: has_key && !base_url.is_empty(),
        base_url,
        has_key,
        organization: None,
    })
}

pub fn connect(app: &AppHandle, state: &Arc<AppState>, base_url: &str, key: &str)
    -> Result<PostizState, String> {
    let normalized = normalize_base_for_display(base_url);
    if normalized.is_empty() {
        return Err("Enter the Postiz address first.".into());
    }
    let key = key.trim();
    if key.is_empty() {
        return Err("Paste the Postiz API key first.".into());
    }
    // Verify before storing, so a wrong key or address never replaces a
    // working connection.
    let response = call(app, "me", &normalized, key, json!({}))?;
    let organization = response.get("organization")
        .and_then(|value| value.get("name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    credentials::store_postiz_key(key)?;
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .set_setting(BASE_URL_SETTING, &normalized)?;
    Ok(PostizState {
        configured: true,
        base_url: normalized,
        has_key: true,
        organization,
    })
}

pub fn disconnect(state: &Arc<AppState>) -> Result<PostizState, String> {
    let _ = credentials::delete_postiz_key()?;
    let base_url = stored_base_url(state)?;
    Ok(PostizState { configured: false, base_url, has_key: false, organization: None })
}

pub fn channels(app: &AppHandle, state: &Arc<AppState>) -> Result<Vec<Value>, String> {
    let base_url = stored_base_url(state)?;
    let key = api_key()?;
    let response = call(app, "channels", &base_url, &key, json!({}))?;
    Ok(response.get("channels").and_then(Value::as_array).cloned().unwrap_or_default())
}

fn new_publication_id() -> String {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis())
        .unwrap_or_default();
    let counter = PUBLICATION_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("pub-{stamp}-{counter}")
}

/// Postiz reports uppercase states, while `postiz_client.py` normalizes them to
/// the lowercase vocabulary Bread stores. Both are accepted so a refresh never
/// lands on "unknown".
fn map_state(raw: &str) -> &'static str {
    match raw.to_ascii_uppercase().as_str() {
        "PUBLISHED" => "published",
        "ERROR" | "FAILED" => "failed",
        "DRAFT" => "draft",
        "QUEUE" | "SCHEDULED" => "scheduled",
        _ => "unknown",
    }
}

pub fn publish(app: &AppHandle, state: &Arc<AppState>, request: PublishRequest)
    -> Result<crate::storage::Publication, String> {
    if !matches!(request.mode.as_str(), "draft" | "schedule" | "now") {
        return Err("Choose draft, schedule, or publish now.".into());
    }
    if request.channel_id.trim().is_empty() {
        return Err("Choose a Postiz channel first.".into());
    }
    let export = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        database.export_record(&request.export_id)?
            .ok_or_else(|| "That rendered clip no longer exists.".to_string())?
    };
    if export.status != "completed" {
        return Err("Wait for the clip to finish rendering before publishing it.".into());
    }
    let output = export.output_path.clone()
        .ok_or_else(|| "This clip has no rendered file yet.".to_string())?;
    if !Path::new(&output).is_file() {
        return Err("The rendered clip is no longer at its saved location.".to_string());
    }
    let base_url = stored_base_url(state)?;
    if base_url.is_empty() {
        return Err("Connect Postiz first.".into());
    }
    let key = api_key()?;

    let publication_id = new_publication_id();
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .create_publication(&NewPublication {
            id: &publication_id,
            export_id: &request.export_id,
            provider: &request.provider_identifier,
            channel_id: &request.channel_id,
            channel_name: request.channel_name.as_deref(),
            mode: &request.mode,
            scheduled_for: request.date.as_deref(),
        })?;

    let outcome = (|| -> Result<(Value, &'static str), String> {
        let uploaded = call(app, "upload", &base_url, &key, json!({ "path": output }))?;
        let media = uploaded.get("media").cloned().unwrap_or(Value::Null);
        if media.get("id").is_none() || media.get("path").is_none() {
            return Err("Postiz did not confirm the clip upload.".into());
        }
        let created = call(app, "create", &base_url, &key, json!({
            "mode": request.mode,
            "date": request.date.clone().unwrap_or_default(),
            "caption": request.caption,
            "channel_id": request.channel_id,
            "provider_identifier": request.provider_identifier,
            "media": media,
        }))?;
        let post = created.get("post").cloned().unwrap_or(Value::Null);
        let status = map_state(post.get("state").and_then(Value::as_str).unwrap_or("QUEUE"));
        Ok((post, status))
    })();

    match outcome {
        Ok((post, status)) => {
            let post_id = post.get("id").and_then(Value::as_str);
            let group = post.get("group").and_then(Value::as_str);
            state.database.lock()
                .map_err(|_| "Database lock is unavailable.".to_string())?
                .update_publication(&publication_id, status, post_id, group, None, None)?;
            loaded(state, &publication_id)
        }
        Err(message) => {
            let _ = state.database.lock()
                .map(|mut database| database.update_publication(
                    &publication_id, "failed", None, None, None, Some(&message)));
            Err(message)
        }
    }
}

fn loaded(state: &Arc<AppState>, id: &str) -> Result<crate::storage::Publication, String> {
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .publication(id)?
        .ok_or_else(|| "That publication record no longer exists.".to_string())
}

pub fn publications(state: &Arc<AppState>, export_id: Option<&str>)
    -> Result<Vec<crate::storage::Publication>, String> {
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .publications(export_id)
}

/// Ask Postiz for the real state of one publication.
///
/// Bread never guesses: until Postiz reports PUBLISHED, a queued post stays
/// `scheduled`. Network failures keep the last known state and report why.
pub fn refresh(app: &AppHandle, state: &Arc<AppState>, publication_id: &str)
    -> Result<crate::storage::Publication, String> {
    let existing = loaded(state, publication_id)?;
    let Some(post_id) = existing.post_id.clone() else {
        return Ok(existing);
    };
    let base_url = stored_base_url(state)?;
    let key = api_key()?;
    let (start, end) = state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .iso_window(30, 30)?;
    let response = call(app, "posts", &base_url, &key, json!({ "start": start, "end": end }))?;
    let posts = response.get("posts").and_then(Value::as_array).cloned().unwrap_or_default();
    let found = posts.into_iter().find(|post| post.get("id").and_then(Value::as_str) == Some(post_id.as_str()));
    let Some(post) = found else {
        return Ok(existing);
    };
    let status = post.get("status").and_then(Value::as_str)
        .map(map_state)
        .unwrap_or_else(|| map_state(post.get("state").and_then(Value::as_str).unwrap_or("")));
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .update_publication(
            publication_id, status, None, None,
            post.get("release_url").and_then(Value::as_str),
            post.get("error").and_then(Value::as_str),
        )?;
    loaded(state, publication_id)
}

pub fn delete(app: &AppHandle, state: &Arc<AppState>, publication_id: &str)
    -> Result<crate::storage::Publication, String> {
    let existing = loaded(state, publication_id)?;
    if let Some(post_id) = existing.post_id.clone() {
        let base_url = stored_base_url(state)?;
        let key = api_key()?;
        match call_detailed(app, "delete", &base_url, &key, json!({ "post_id": post_id })) {
            Ok(_) => {}
            // Postiz answers 404 when the post is already gone; that is the
            // state Bread wanted, so it is not an error.
            Err(failure) if failure.code.as_deref() == Some("not_found") => {}
            Err(failure) => return Err(failure.message),
        }
    }
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .update_publication(publication_id, "deleted", None, None, None, None)?;
    loaded(state, publication_id)
}
