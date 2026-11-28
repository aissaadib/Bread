//! YouTube channel connection, metadata review, resumable upload and cleanup.
//!
//! Everything here talks to Google's official endpoints only:
//! `accounts.google.com` for OAuth 2.0 (installed-application loopback flow with
//! PKCE and a `state` value), `oauth2.googleapis.com` for token refresh and
//! revocation, and the YouTube Data API v3 for `channels.list`, resumable
//! `videos.insert`, `videos.list` and nothing else.
//!
//! The refresh token and the Google client secret live in Windows Credential
//! Manager (`Bread/YouTube/*`). They never enter SQLite, the webview, an event,
//! a log line or a command argument.

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{BufRead, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager};

use crate::{
    credentials,
    storage::{Database, ExportRecord},
    youtube_metadata::{self, ClipEvidence},
    youtube_store::{NewYoutubeUpload, QueueClip, ShortsFacts, YoutubeAccount, YoutubeStorageTotals, YoutubeUpload},
    AppState,
};

const AUTH_ENDPOINT: &str = "https://accounts.google.com/o/oauth2/v2/auth";
const TOKEN_ENDPOINT: &str = "https://oauth2.googleapis.com/token";
const REVOKE_ENDPOINT: &str = "https://oauth2.googleapis.com/revoke";
const API_ROOT: &str = "https://www.googleapis.com/youtube/v3";
/// Resumable upload sessions are started on the upload host, not the data host.
/// Google answers the data host with a bare 400 `INVALID_ARGUMENT`.
const UPLOAD_ROOT: &str = "https://www.googleapis.com/upload/youtube/v3";
const SCOPES: &str = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly";
const REFRESH_TARGET: &str = "Bread/YouTube/RefreshToken";
const SECRET_TARGET: &str = "Bread/YouTube/ClientSecret";
const CLIENT_ID_SETTING: &str = "youtube.client_id";
const SETTINGS_KEY: &str = "youtube.settings";
/// Why the last sign-in attempt stopped after Google handed back a code. Kept so
/// the panel can explain a failed connection even after a restart, and cleared
/// as soon as one attempt finishes.
const CONNECT_ERROR_KEY: &str = "youtube.last_error";
const AUTH_TIMEOUT: Duration = Duration::from_secs(300);
const UPLOAD_CHUNK: u64 = 8 * 1024 * 1024;
const MAX_ATTEMPTS: u32 = 5;

#[derive(Default)]
pub struct YoutubeRuntime {
    access: Option<(String, Instant)>,
    connect: Option<Instant>,
    cancels: HashMap<String, Arc<AtomicBool>>,
    active: HashSet<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct YoutubeSettings {
    pub default_privacy: String,
    pub auto_queue: bool,
    pub require_review: bool,
    pub delete_clip_after_processing: bool,
    pub delete_source_after_uploads: bool,
}

impl Default for YoutubeSettings {
    fn default() -> Self {
        Self {
            // Bread publishes publicly; there is no other upload mode any more.
            default_privacy: "public".into(),
            auto_queue: true,
            require_review: true,
            delete_clip_after_processing: false,
            delete_source_after_uploads: false,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct YoutubeState {
    configured: bool,
    connected: bool,
    channel: Option<YoutubeAccount>,
    settings: YoutubeSettings,
    client_id_setting: Option<String>,
    uploading: u32,
    last_error: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueueEntry {
    #[serde(flatten)]
    clip: QueueClip,
    file_present: bool,
    file_size_bytes: u64,
    /// Whether YouTube would treat this render as a Short.
    shorts_eligible: bool,
    /// Why it would not, in the user's words, when it would not.
    shorts_note: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StorageReport {
    total_clip_bytes: u64,
    recovered_bytes: u64,
    removed_clip_count: u64,
    retained_sources: u64,
    uploaded_clips: u64,
    pending_uploads: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UploadRequest {
    pub export_ids: Vec<String>,
    pub made_for_kids: Option<bool>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UploadOutcome {
    items: Vec<YoutubeUpload>,
    errors: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetadataEdit {
    pub export_id: String,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub category_id: Option<String>,
    pub privacy: Option<String>,
    pub made_for_kids: Option<bool>,
}

/// A classified Google answer. `retryable` marks the transient conditions that
/// deserve exponential backoff; authorization, validation and quota problems are
/// permanent until the user acts and must not be retried in a loop.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub code: &'static str,
    pub message: String,
    pub retryable: bool,
}

impl ApiError {
    fn new(code: &'static str, message: impl Into<String>, retryable: bool) -> Self {
        Self { code, message: message.into(), retryable }
    }
}

fn http() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Bread/0.5 (YouTube integration)")
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_default()
    })
}

fn emit(app: &AppHandle, value: Value) {
    let _ = app.emit("youtube-event", value);
}

fn unique_id(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or_default();
    format!("{prefix}-{nanos:x}")
}

// ---------------------------------------------------------------------------
// Secure randomness and the browser hand-off
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn random_bytes(length: usize) -> Result<Vec<u8>, String> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(algorithm: *mut u8, buffer: *mut u8, length: u32, flags: u32) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let mut buffer = vec![0u8; length];
    let status = unsafe {
        BCryptGenRandom(std::ptr::null_mut(), buffer.as_mut_ptr(), length as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG)
    };
    if status != 0 {
        return Err("Windows could not produce a secure random value for the sign-in request.".into());
    }
    Ok(buffer)
}

#[cfg(not(windows))]
fn random_bytes(length: usize) -> Result<Vec<u8>, String> {
    Err("YouTube sign-in uses Windows secure randomness.".into())
}

fn random_token(length: usize) -> Result<String, String> {
    Ok(URL_SAFE_NO_PAD.encode(random_bytes(length)?))
}

/// Open the system browser at Google's consent screen. `ShellExecuteW` receives
/// the URL as a parameter, so nothing is parsed by a shell.
#[cfg(windows)]
fn open_browser(url: &str) -> Result<(), String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            window: *mut std::ffi::c_void,
            operation: *const u16,
            file: *const u16,
            parameters: *const u16,
            directory: *const u16,
            show: i32,
        ) -> isize;
    }
    fn wide(value: &str) -> Vec<u16> {
        OsStr::new(value).encode_wide().chain(std::iter::once(0)).collect()
    }
    let operation = wide("open");
    let file = wide(url);
    let result = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            operation.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
        )
    };
    if result <= 32 {
        return Err("Windows could not open your browser for the Google sign-in.".into());
    }
    Ok(())
}

#[cfg(not(windows))]
fn open_browser(_url: &str) -> Result<(), String> {
    Err("Opening the Google sign-in page is implemented for Windows.".into())
}

fn escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Bare links in a message (Google hands back an activation URL) become real
/// links on the page the browser is already showing.
fn linkify(escaped: &str) -> String {
    let mut out = String::with_capacity(escaped.len());
    for (index, token) in escaped.split(' ').enumerate() {
        if index > 0 {
            out.push(' ');
        }
        let trimmed = token.trim_end_matches(&['.', ',', ')', ';'][..]);
        let trailing = &token[trimmed.len()..];
        if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
            out.push_str(&format!(
                "<a href=\"{trimmed}\" target=\"_blank\" rel=\"noreferrer\">{trimmed}</a>"
            ));
        } else {
            out.push_str(trimmed);
        }
        out.push_str(trailing);
    }
    out
}

fn consent_page(message: &str, ok: bool) -> String {
    let accent = if ok { "#7fbf6a" } else { "#d0705f" };
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Bread</title>\
         <style>body{{background:#14130f;color:#efe7d6;font:16px/1.6 system-ui,sans-serif;\
         display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}}\
         main{{max-width:34rem;padding:2.5rem;border:1px solid #37332a;border-radius:6px}}\
         h1{{font-size:1.1rem;letter-spacing:.02em;margin:0 0 .75rem;color:{accent}}}\
         p{{margin:0;color:#c9c0ad}}\
         a{{color:{accent};text-decoration:underline;word-break:break-all}}</style></head>\
         <body><main><h1>{}</h1>\
         <p>{}</p><p style=\"margin-top:1rem;color:#8f8878\">You can close this tab and return to Bread.</p>\
         </main></body></html>",
        if ok { "Bread is connected" } else { "Bread could not finish connecting" },
        linkify(&escape_html(message))
    )
}

// ---------------------------------------------------------------------------
// Client configuration
// ---------------------------------------------------------------------------

fn valid_client_id(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.len() <= 200
        && trimmed.ends_with(".apps.googleusercontent.com")
        && trimmed
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.'))
}

fn valid_secret(value: &str) -> bool {
    let trimmed = value.trim();
    (8..=8192).contains(&trimmed.len())
        && !trimmed.chars().any(|character| character.is_whitespace() || character.is_control())
}

fn stored_client_id(database: &Database) -> Result<Option<String>, String> {
    let from_env = std::env::var("BREAD_GOOGLE_CLIENT_ID").ok().map(|value| value.trim().to_string());
    if let Some(value) = from_env.filter(|value| valid_client_id(value)) {
        return Ok(Some(value));
    }
    Ok(database.setting(CLIENT_ID_SETTING)?.map(|value| value.trim().to_string()).filter(|value| !value.is_empty()))
}

fn google_credentials(database: &Database) -> Result<(String, String), String> {
    let client_id = stored_client_id(database)?.ok_or_else(|| {
        "YouTube is not configured yet. Add a Google OAuth desktop client ID and secret in the YouTube panel first."
            .to_string()
    })?;
    let secret = match std::env::var("BREAD_GOOGLE_CLIENT_SECRET").ok().filter(|value| valid_secret(value)) {
        Some(value) => value,
        None => credentials::load_platform(SECRET_TARGET)?
            .ok_or_else(|| "The Google OAuth client secret is missing. Add it in the YouTube panel.".to_string())?,
    };
    Ok((client_id, secret.trim().to_string()))
}

pub fn configure(state: &Arc<AppState>, client_id: &str, client_secret: &str) -> Result<YoutubeState, String> {
    let client_id = client_id.trim();
    if !valid_client_id(client_id) {
        return Err("Paste the client ID from a Google OAuth \"Desktop app\" credential (it ends with .apps.googleusercontent.com).".into());
    }
    let secret = client_secret.trim();
    if !valid_secret(secret) {
        return Err("Paste the client secret exactly as Google shows it.".into());
    }
    credentials::store_platform(SECRET_TARGET, secret)?;
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .set_setting(CLIENT_ID_SETTING, client_id)?;
    snapshot(state)
}

pub fn configure_secret_only(state: &Arc<AppState>, client_secret: &str) -> Result<YoutubeState, String> {
    let secret = client_secret.trim();
    if !valid_secret(secret) {
        return Err("Paste the client secret exactly as Google shows it.".into());
    }
    credentials::store_platform(SECRET_TARGET, secret)?;
    snapshot(state)
}

fn settings(database: &Database) -> Result<YoutubeSettings, String> {
    let raw = database.setting(SETTINGS_KEY)?;
    let mut parsed = raw
        .and_then(|value| serde_json::from_str::<YoutubeSettings>(&value).ok())
        .unwrap_or_default();
    // Uploads are public now, so a choice saved by an older build is upgraded
    // here instead of quietly uploading the next clip the old way.
    parsed.default_privacy = "public".into();
    Ok(parsed)
}

pub fn save_settings(state: &Arc<AppState>, next: YoutubeSettings) -> Result<YoutubeSettings, String> {
    if !matches!(next.default_privacy.as_str(), "private" | "unlisted" | "public") {
        return Err("Choose private, unlisted or public.".into());
    }
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    database.set_setting(SETTINGS_KEY, &serde_json::to_string(&next).map_err(|error| error.to_string())?)?;
    Ok(next)
}

pub fn snapshot(state: &Arc<AppState>) -> Result<YoutubeState, String> {
    let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    let client_id_setting = stored_client_id(&database)?;
    // A client supplied through the environment counts as configured; nothing is
    // written to disk for it, and the panel still asks for the fallback values.
    let secret_available = credentials::has_platform(SECRET_TARGET)
        || std::env::var("BREAD_GOOGLE_CLIENT_SECRET").map(|value| valid_secret(&value)).unwrap_or(false);
    let configured = client_id_setting.is_some() && secret_available;
    let channel = database.youtube_account()?;
    let has_refresh = credentials::has_platform(REFRESH_TARGET);
    let settings = settings(&database)?;
    let last_error = database.setting(CONNECT_ERROR_KEY)?
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let uploading = state
        .youtube
        .lock()
        .map(|runtime| runtime.active.len() as u32)
        .unwrap_or(0);
    Ok(YoutubeState {
        configured,
        connected: has_refresh && channel.is_some(),
        channel,
        settings,
        client_id_setting,
        uploading,
        last_error,
    })
}

// ---------------------------------------------------------------------------
// OAuth
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ChannelInfo {
    pub id: String,
    pub title: String,
    pub handle: Option<String>,
    pub avatar: Option<String>,
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut values = HashMap::new();
    for pair in query.split('&') {
        let mut parts = pair.splitn(2, '=');
        let key = parts.next().unwrap_or_default();
        let value = parts.next().unwrap_or_default();
        if key.is_empty() {
            continue;
        }
        values.insert(percent_decode(key), percent_decode(value));
    }
    values
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                let hex = &value[index + 1..index + 3];
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    Err(_) => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

/// One HTTP request from the loopback listener. Only the request line is needed.
fn read_request(target: &mut TcpStream) -> Option<(String, String)> {
    let mut reader = std::io::BufReader::new(target.try_clone().ok()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    Some((method, path))
}

fn respond(target: &mut TcpStream, body: &str) {
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = target.write_all(response.as_bytes());
    let _ = target.flush();
}

/// Begin the installed-application loopback flow.
///
/// Returns the canonical consent URL so the panel can show it (and re-open it)
/// while the listener waits. The exchange itself happens on a background thread
/// so the UI is never blocked by the browser round trip.
pub fn connect(app: &AppHandle, state: &Arc<AppState>) -> Result<String, String> {
    let client_id = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        let (client_id, _) = google_credentials(&database)?;
        client_id
    };
    {
        let mut runtime = state.youtube.lock().map_err(|_| "YouTube state is unavailable.".to_string())?;
        if let Some(started) = runtime.connect {
            if started.elapsed() < AUTH_TIMEOUT {
                return Err("A Google sign-in is already waiting in your browser. Finish it, or wait a few minutes and try again.".into());
            }
        }
        runtime.connect = Some(Instant::now());
    }

    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("Could not open a local port for the Google sign-in: {error}"))?;
    let port = listener.local_addr().map_err(|error| error.to_string())?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}");
    let oauth_state = random_token(24)?;
    let verifier = random_token(48)?;
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));

    let auth_url = format!(
        "{AUTH_ENDPOINT}?client_id={client_id}&redirect_uri={redirect_uri}&response_type=code&scope={}&access_type=offline&prompt=consent&include_granted_scopes=true&state={oauth_state}&code_challenge={challenge}&code_challenge_method=S256",
        SCOPES.replace(' ', "%20"),
    );

    let app_thread = app.clone();
    let state_thread = Arc::clone(state);
    let expected_state = oauth_state.clone();
    let verifier_thread = verifier.clone();
    let redirect_thread = redirect_uri.clone();
    let client_id_thread = client_id.clone();

    if let Err(error) = open_browser(&auth_url) {
        let _ = state.youtube.lock().map(|mut runtime| runtime.connect = None);
        return Err(format!("{error} Open this address manually: {auth_url}"));
    }

    emit(app, json!({"type":"authorization-pending","url":auth_url}));

    thread::spawn(move || {
        let outcome = (|| -> Result<ChannelInfo, String> {
            listener.set_nonblocking(false).ok();
            let deadline = Instant::now() + AUTH_TIMEOUT;
            loop {
                if Instant::now() > deadline {
                    return Err("The Google sign-in was not completed in time. Try Connect YouTube again.".into());
                }
                listener.set_nonblocking(true).ok();
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).ok();
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let Some((method, path)) = read_request(&mut stream) else { continue };
                        if method != "GET" {
                            respond(&mut stream, &consent_page("Unexpected request.", false));
                            continue;
                        }
                        let query = path.split_once('?').map(|(_, value)| value).unwrap_or("");
                        let values = parse_query(query);
                        if let Some(error) = values.get("error") {
                            let message = if error == "access_denied" {
                                "The Google sign-in was cancelled.".to_string()
                            } else {
                                format!("Google reported: {error}")
                            };
                            respond(&mut stream, &consent_page(&message, false));
                            return Err(message);
                        }
                        let returned_state = values.get("state").cloned().unwrap_or_default();
                        if returned_state != expected_state {
                            respond(&mut stream, &consent_page("The sign-in response did not match this request.", false));
                            return Err("The Google sign-in response did not match this request. Nothing was connected.".into());
                        }
                        let Some(code) = values.get("code").cloned() else {
                            respond(&mut stream, &consent_page("Google did not return an authorization code.", false));
                            return Err("Google did not return an authorization code.".into());
                        };
                        // Answer the browser only after the connection is really
                        // stored. This page used to say "Bread is connected" before
                        // the token exchange ran, so a failed exchange still left the
                        // user reading a success screen while Bread stayed
                        // disconnected. A failure now says why, where the user is
                        // looking, instead of inside the collapsed panel.
                        let outcome = store_connection(
                            &state_thread, &client_id_thread, &code, &verifier_thread, &redirect_thread,
                        );
                        match &outcome {
                            Ok(channel) => respond(&mut stream, &consent_page(
                                &format!("Connected to “{}”. Bread uploads to this channel only.", channel.title),
                                true,
                            )),
                            Err(message) => respond(&mut stream, &consent_page(message, false)),
                        }
                        drop(stream);
                        break outcome;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(150));
                        continue;
                    }
                    Err(error) => return Err(format!("The local sign-in listener stopped: {error}")),
                }
            }
        })();

        match outcome {
            Ok(channel) => emit(&app_thread, json!({"type":"connected","channel":channel})),
            Err(message) => {
                if let Ok(mut runtime) = state_thread.youtube.lock() {
                    runtime.connect = None;
                }
                // Remember the reason (never a token) so reopening the panel still
                // explains why the connection did not stick.
                if let Ok(mut database) = state_thread.database.lock() {
                    let stored: String = message
                        .chars()
                        .filter(|character| !character.is_control())
                        .take(400)
                        .collect();
                    let _ = database.set_setting(CONNECT_ERROR_KEY, &stored);
                }
                emit(&app_thread, json!({"type":"error","message":message}));
            }
        }
    });

    Ok(auth_url)
}

/// Finish the sign-in: exchange the code, read the channel, then persist the
/// refresh token and the channel identity. Nothing reports success before this
/// function does, so the panel and the browser page only ever describe a
/// connection that was actually saved.
fn store_connection(
    state: &Arc<AppState>,
    client_id: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<ChannelInfo, String> {
    let secret = credentials::load_platform(SECRET_TARGET)?
        .ok_or_else(|| "The Google OAuth client secret is missing. Add it in the YouTube panel.".to_string())?;
    let tokens = exchange_code(client_id, &secret, code, verifier, redirect_uri)?;
    let refresh = tokens.get("refresh_token").and_then(Value::as_str)
        .ok_or_else(|| "Google did not return a refresh token. Remove Bread from your Google account's third-party access and connect again.".to_string())?
        .to_string();
    let access = tokens.get("access_token").and_then(Value::as_str)
        .ok_or_else(|| "Google did not return an access token.".to_string())?
        .to_string();
    // `channels.list` needs the YouTube Data API enabled on the OAuth client's
    // project, so a project-level refusal is reported before anything is saved.
    let channel = fetch_channel(&access)?;
    credentials::store_platform(REFRESH_TARGET, &refresh)?;
    {
        let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        database.save_youtube_account(
            &channel.id, &channel.title, channel.handle.as_deref(), channel.avatar.as_deref(), SCOPES,
        )?;
        database.set_setting(CONNECT_ERROR_KEY, "")?;
    }
    let mut runtime = state.youtube.lock().map_err(|_| "YouTube state is unavailable.".to_string())?;
    runtime.access = Some((access, Instant::now()));
    runtime.connect = None;
    Ok(channel)
}

fn exchange_code(client_id: &str, secret: &str, code: &str, verifier: &str, redirect_uri: &str)
    -> Result<Value, String> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()
        .map_err(|error| format!("Could not start the sign-in exchange: {error}"))?;
    runtime.block_on(async {
        let response = http()
            .post(TOKEN_ENDPOINT)
            .form(&[
                ("client_id", client_id),
                ("client_secret", secret),
                ("code", code),
                ("code_verifier", verifier),
                ("grant_type", "authorization_code"),
                ("redirect_uri", redirect_uri),
            ])
            .send()
            .await
            .map_err(|error| format!("Google could not be reached to finish the sign-in: {error}"))?;
        let status = response.status();
        let body: Value = response.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            let code = body.get("error").and_then(Value::as_str).unwrap_or_default();
            let detail = body.get("error_description").and_then(Value::as_str)
                .or_else(|| body.get("error").and_then(Value::as_str))
                .unwrap_or("Google rejected the authorization code.");
            let message = match code {
                "invalid_client" => "Google rejected this OAuth client ID and secret. Make sure both come from the same Google OAuth \"Desktop app\" credential, then paste them again.",
                "unauthorized_client" => "This Google OAuth client cannot use the installed-app sign-in. Create an OAuth client of type \"Desktop app\", paste its values in the YouTube panel, then connect again.",
                "redirect_uri_mismatch" => "Google rejected the local redirect address. Use an OAuth client of type \"Desktop app\" and connect again.",
                "invalid_grant" => "That Google sign-in code expired or was already used. Click Connect YouTube and finish in the same browser.",
                _ => return Err(format!("Google rejected the sign-in: {detail}")),
            };
            return Err(message.to_string());
        }
        Ok(body)
    })
}

async fn fetch_channel_async(token: &str) -> Result<ChannelInfo, ApiError> {
    let response = http()
        .get(format!("{API_ROOT}/channels?part=snippet,contentDetails&mine=true"))
        .bearer_auth(token)
        .send()
        .await
        .map_err(|error| ApiError::new("network", format!("YouTube could not be reached: {error}"), true))?;
    let status = response.status();
    let body: Value = response.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(classify(status.as_u16(), &body));
    }
    let items = body.get("items").and_then(Value::as_array).cloned().unwrap_or_default();
    let Some(channel) = items.first() else {
        return Err(ApiError::new(
            "no_channel",
            "That Google account has no YouTube channel. Pick an account that owns a channel.",
            false,
        ));
    };
    let snippet = channel.get("snippet").cloned().unwrap_or(Value::Null);
    Ok(ChannelInfo {
        id: channel.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
        title: snippet.get("title").and_then(Value::as_str).unwrap_or("YouTube channel").to_string(),
        handle: snippet.get("customUrl").and_then(Value::as_str).map(str::to_string),
        avatar: snippet
            .get("thumbnails")
            .and_then(|thumbs| thumbs.get("default"))
            .and_then(|thumb| thumb.get("url"))
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

fn fetch_channel(token: &str) -> Result<ChannelInfo, String> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()
        .map_err(|error| format!("Could not read the channel: {error}"))?;
    runtime.block_on(fetch_channel_async(token)).map_err(|error| error.message)
}

fn classify(status: u16, body: &Value) -> ApiError {
    let reason = body
        .get("error")
        .and_then(|error| error.get("errors"))
        .and_then(Value::as_array)
        .and_then(|errors| errors.first())
        .and_then(|first| first.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let detail = body
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match (status, reason.as_str()) {
        (401, _) => ApiError::new("auth", "YouTube authorization expired. Reconnect your channel in Bread.", false),
        (403, "quotaExceeded" | "dailyLimitExceeded") => ApiError::new(
            "quota",
            "The YouTube API quota for this Google Cloud project is used up. Wait for the daily reset or raise the quota.",
            false,
        ),
        (403, "rateLimitExceeded" | "userRateLimitExceeded") => {
            ApiError::new("rate_limit", "YouTube is rate-limiting Bread. Try again in a minute.", true)
        }
        (403, "accessNotConfigured" | "serviceDisabled") => {
            // Google puts the exact activation link for the project in its own
            // message, so keep it: the user should not have to find the project
            // behind the OAuth client themselves.
            let mut message = "The YouTube Data API v3 is not enabled for this Google Cloud project. Open Google Cloud → APIs & Services → Library, enable \"YouTube Data API v3\", wait a minute, then connect again.".to_string();
            if !detail.is_empty() {
                message.push_str(" Google said: ");
                message.push_str(&detail);
            }
            ApiError::new("api_disabled", message, false)
        }
        (403, "insufficientPermissions" | "forbidden") => ApiError::new(
            "auth",
            "This channel did not grant upload permission. Disconnect, then connect again and accept the YouTube permissions.",
            false,
        ),
        (403, _) => ApiError::new("auth", format!("YouTube refused the request{}", if detail.is_empty() { ".".to_string() } else { format!(": {detail}") }), false),
        (404 | 410, _) => ApiError::new("session_expired", "The upload session expired. Bread will start a new one.", false),
        (429, _) => ApiError::new("rate_limit", "YouTube asked Bread to slow down. Retrying shortly.", true),
        (500..=599, _) => ApiError::new("network", format!("YouTube had a server error ({status}). Retrying."), true),
        (400, _) => {
            // Google's generic "invalid argument" hides which field it refused, so
            // its own reason code is kept with the message.
            let mut message = format!("YouTube rejected the clip details{}", if detail.is_empty() { ".".to_string() } else { format!(": {detail}") });
            if !reason.is_empty() {
                message.push_str(&format!(" ({reason})"));
            }
            ApiError::new("invalid_metadata", message, false)
        }
        _ => ApiError::new("upload_failed", format!("YouTube rejected the request ({status}){}", if detail.is_empty() { ".".to_string() } else { format!(": {detail}") }), false),
    }
}

pub async fn access_token(state: &Arc<AppState>) -> Result<String, ApiError> {
    {
        let runtime = state.youtube.lock().map_err(|_| ApiError::new("auth", "YouTube state is unavailable.", false))?;
        if let Some((token, issued)) = runtime.access.as_ref() {
            if issued.elapsed() < Duration::from_secs(50 * 60) {
                return Ok(token.clone());
            }
        }
    }
    let refresh = credentials::load_platform(REFRESH_TARGET)
        .map_err(|error| ApiError::new("auth", error, false))?
        .ok_or_else(|| ApiError::new("auth", "Connect your YouTube channel first.", false))?;
    let (client_id, secret) = {
        let database = state.database.lock().map_err(|_| ApiError::new("auth", "Database lock is unavailable.", false))?;
        google_credentials(&database).map_err(|error| ApiError::new("auth", error, false))?
    };
    let response = http()
        .post(TOKEN_ENDPOINT)
        .form(&[
            ("client_id", client_id.as_str()),
            ("client_secret", secret.as_str()),
            ("refresh_token", refresh.as_str()),
            ("grant_type", "refresh_token"),
        ])
        .send()
        .await
        .map_err(|error| ApiError::new("network", format!("Google could not be reached to refresh the connection: {error}"), true))?;
    let status = response.status();
    let body: Value = response.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        let reason = body.get("error").and_then(Value::as_str).unwrap_or("invalid_grant");
        if reason == "invalid_grant" {
            return Err(ApiError::new(
                "auth",
                "Google no longer accepts this connection. Disconnect and connect your channel again.",
                false,
            ));
        }
        return Err(classify(status.as_u16(), &body));
    }
    let token = body.get("access_token").and_then(Value::as_str)
        .ok_or_else(|| ApiError::new("auth", "Google did not return an access token.", false))?
        .to_string();
    let mut runtime = state.youtube.lock().map_err(|_| ApiError::new("auth", "YouTube state is unavailable.", false))?;
    runtime.access = Some((token.clone(), Instant::now()));
    Ok(token)
}

pub fn refresh_connection(app: &AppHandle, state: &Arc<AppState>) -> Result<YoutubeState, String> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()
        .map_err(|error| format!("Could not refresh the channel: {error}"))?;
    let channel = runtime.block_on(async {
        let token = access_token(state).await?;
        fetch_channel_async(&token).await
    }).map_err(|error: ApiError| error.message)?;
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    let previous = database.youtube_account()?;
    if let Some(previous) = previous {
        if previous.channel_id != channel.id {
            emit(app, json!({
                "type":"channel-changed",
                "message":format!("The connected Google account now reports the channel “{}” instead of “{}”.", channel.title, previous.channel_title)
            }));
        }
    }
    database.touch_youtube_account(&channel.id, &channel.title, channel.handle.as_deref(), channel.avatar.as_deref())?;
    drop(database);
    snapshot(state)
}

pub fn disconnect(state: &Arc<AppState>) -> Result<YoutubeState, String> {
    if let Ok(Some(refresh)) = credentials::load_platform(REFRESH_TARGET) {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build();
        if let Ok(runtime) = runtime {
            runtime.block_on(async {
                let _ = http()
                    .post(REVOKE_ENDPOINT)
                    .form(&[("token", refresh.as_str())])
                    .send()
                    .await;
            });
        }
    }
    let _ = credentials::delete_platform(REFRESH_TARGET)?;
    {
        let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        database.clear_youtube_account()?;
        database.set_setting(CONNECT_ERROR_KEY, "")?;
    }
    if let Ok(mut runtime) = state.youtube.lock() {
        runtime.access = None;
        runtime.connect = None;
    }
    snapshot(state)
}

// ---------------------------------------------------------------------------
// Queue and metadata
// ---------------------------------------------------------------------------

fn ensure_upload_row(state: &Arc<AppState>, export_id: &str) -> Result<YoutubeUpload, String> {
    if let Some(existing) = state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .youtube_upload_for_export(export_id)?
    {
        return Ok(existing);
    }
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    let clips = database.queue_clips(200)?;
    let clip = clips.into_iter().find(|clip| clip.export_id == export_id)
        .ok_or_else(|| "That clip is no longer available for publishing.".to_string())?;
    let export = database.export_record(export_id)?
        .ok_or_else(|| "That rendered clip no longer exists.".to_string())?;
    if export.status != "completed" {
        return Err("Wait for the clip to finish rendering before publishing it.".to_string());
    }
    let output = export.output_path.clone()
        .ok_or_else(|| "This clip has no rendered file yet.".to_string())?;
    let Some(output_path) = Path::new(&output).exists().then(|| PathBuf::from(&output)) else {
        return Err("The rendered clip is no longer at its saved location.".to_string());
    };
    let excerpt = database.transcript_excerpt(&clip.job_id, clip.start_ms, clip.end_ms)?;
    let evidence = ClipEvidence {
        source_title: clip.source_title.clone().unwrap_or_else(|| clip.source_name.clone()),
        uploader: clip.uploader.clone(),
        clip_title: clip.clip_title.clone(),
        segment_text: clip.segment_text.clone(),
        transcript_excerpt: excerpt,
        duration_ms: clip.end_ms.saturating_sub(clip.start_ms),
    };
    let mut metadata = youtube_metadata::generate(&evidence);
    // Never repeat an existing title verbatim.
    let taken: Vec<String> = database.list_youtube_uploads(200)?.into_iter().map(|upload| upload.title).collect();
    if taken.iter().any(|title| title.eq_ignore_ascii_case(&metadata.title)) {
        let mut items = vec![metadata.clone(), metadata];
        youtube_metadata::make_titles_distinct(&mut items);
        metadata = items.pop().unwrap_or_else(|| youtube_metadata::generate(&evidence));
    }
    let size = fs::metadata(&output_path).ok().map(|meta| meta.len());
    let privacy = settings(&database)?.default_privacy;
    let id = unique_id("yt");
    database.insert_youtube_upload(&NewYoutubeUpload {
        id: &id,
        export_id,
        source_id: Some(clip.source_id),
        file_path: &output,
        file_size_bytes: size,
        title: &metadata.title,
        description: &metadata.description,
        tags_json: &serde_json::to_string(&metadata.tags).unwrap_or_else(|_| "[]".into()),
        category_id: &metadata.category_id,
        privacy: &privacy,
        made_for_kids: None,
        metadata_source: &metadata.generator,
    })?;
    database.youtube_upload(&id)?
        .ok_or_else(|| "The publishing record could not be created.".to_string())
}

pub fn queue(app: &AppHandle, state: &Arc<AppState>) -> Result<Vec<QueueEntry>, String> {
    let clips = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?.queue_clips(200)?;
    let auto_queue = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        settings(&database)?.auto_queue
    };
    let mut entries = Vec::new();
    for clip in clips {
        let mut clip = clip;
        if clip.upload.is_none() && auto_queue && clip.output_path.as_deref().is_some_and(|path| Path::new(path).exists()) {
            if let Ok(upload) = ensure_upload_row(state, &clip.export_id) {
                clip.upload = Some(upload);
            }
        }
        // Drafts written before the Shorts hashtag existed get it here, so the
        // review fields show exactly what will be sent.
        let mut backfill: Option<(String, String)> = None;
        if let Some(upload) = clip.upload.as_ref() {
            if upload.state == "draft" {
                let description = youtube_metadata::ensure_shorts_hashtags(&upload.description, &upload.tags);
                if description != upload.description {
                    backfill = Some((upload.id.clone(), description));
                }
            }
        }
        if let Some((id, description)) = backfill {
            if let Ok(mut database) = state.database.lock() {
                let _ = database.set_youtube_description(&id, &description);
                if let Ok(Some(refreshed)) = database.youtube_upload(&id) {
                    clip.upload = Some(refreshed);
                }
            }
        }
        let size = clip.output_path.as_deref()
            .and_then(|path| fs::metadata(path).ok())
            .map(|meta| meta.len())
            .unwrap_or(0);
        let shorts_note = state.database.lock().ok()
            .and_then(|database| database.export_shorts_facts(&clip.export_id).ok())
            .flatten()
            .as_ref()
            .and_then(shorts_problem);
        entries.push(QueueEntry {
            file_present: size > 0,
            file_size_bytes: size,
            shorts_eligible: shorts_note.is_none(),
            shorts_note,
            clip,
        });
    }
    let _ = app;
    Ok(entries)
}

pub fn edit_metadata(state: &Arc<AppState>, edit: MetadataEdit) -> Result<YoutubeUpload, String> {
    youtube_metadata::validate_metadata(&edit.title, &edit.description, &edit.tags)?;
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    let upload = database.youtube_upload_for_export(&edit.export_id)?
        .ok_or_else(|| "That clip is not in the publishing queue yet.".to_string())?;
    if matches!(upload.state.as_str(), "uploading" | "preparing") {
        return Err("This clip is uploading. Wait for it to finish before changing its details.".to_string());
    }
    let privacy = edit.privacy.unwrap_or(upload.privacy.clone());
    if !matches!(privacy.as_str(), "private" | "unlisted" | "public") {
        return Err("Choose private, unlisted or public.".to_string());
    }
    let category = edit.category_id.unwrap_or(upload.category_id.clone());
    let tags_json = serde_json::to_string(&edit.tags).map_err(|error| error.to_string())?;
    database.update_youtube_metadata(
        &upload.id,
        edit.title.trim(),
        &edit.description,
        &tags_json,
        &category,
        &privacy,
        edit.made_for_kids.or(upload.made_for_kids),
    )?;
    database.youtube_upload(&upload.id)?
        .ok_or_else(|| "That publishing record no longer exists.".to_string())
}

// ---------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------

fn youtube_url(video_id: &str) -> String {
    format!("https://www.youtube.com/watch?v={video_id}")
}

fn chunk_range(start: u64, length: u64, total: u64) -> String {
    format!("bytes {}-{}/{}", start, start + length - 1, total)
}

/// Google answers a status probe with `Range: bytes=0-<last byte received>`.
fn committed_offset(range_header: Option<&str>) -> Option<u64> {
    let header = range_header?.trim();
    let spec = header.strip_prefix("bytes=")?;
    let last = spec.split('-').nth(1)?.split('/').next()?.trim();
    last.parse::<u64>().ok().map(|value| value + 1)
}

fn retry_delay(attempt: u32, retry_after: Option<u64>) -> Duration {
    match retry_after {
        Some(seconds) => Duration::from_secs(seconds.clamp(1, 60)),
        None => Duration::from_secs(1u64 << attempt.min(5)),
    }
}

/// A Short is a square or vertical video of at most three minutes. Bread writes
/// vertical and square renders at 1080x1920 and 1080x1080, so only an `original`
/// export can come out 16:9 — and YouTube publishes that as a normal video no
/// matter which hashtags the description carries.
fn shorts_problem(facts: &ShortsFacts) -> Option<String> {
    if facts.duration_ms > youtube_metadata::MAX_SHORTS_MS {
        let seconds = (facts.duration_ms as f64 / 1000.0).round() as u64;
        return Some(format!(
            "it runs {seconds} s and Shorts stop at {} s. Render a shorter range and upload that.",
            youtube_metadata::MAX_SHORTS_MS / 1000
        ));
    }
    let (width, height) = match facts.aspect.as_str() {
        "vertical" => (1080, 1920),
        "square" => (1080, 1080),
        _ => (facts.width, facts.height),
    };
    if width > 0 && height > 0 && width > height {
        return Some(
            "it is rendered 16:9, so YouTube would publish it as a normal video. Re-render it with Vertical or Square framing.".to_string()
        );
    }
    None
}

fn is_inside(root: &Path, candidate: &Path) -> bool {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let candidate = candidate.canonicalize().unwrap_or_else(|_| candidate.to_path_buf());
    let root_text = root.to_string_lossy().replace('\\', "/").to_lowercase();
    let candidate_text = candidate.to_string_lossy().replace('\\', "/").to_lowercase();
    candidate_text == root_text || candidate_text.starts_with(&format!("{root_text}/"))
}

fn managed_roots(app: &AppHandle, state: &Arc<AppState>) -> Vec<PathBuf> {
    let mut roots = vec![state.data_dir.clone()];
    if let Ok(downloads) = app.path().download_dir() {
        roots.push(downloads.join("Bread Shorts"));
    }
    roots
}

/// The deletion gate. Every condition is required, in this order, before a file
/// may be removed from disk.
pub fn cleanup_preconditions(
    state: &str,
    processed_at: Option<&str>,
    video_id: Option<&str>,
    video_url: Option<&str>,
    setting_enabled: bool,
) -> Result<(), String> {
    if state != "succeeded" {
        return Err("Bread only removes a local clip after YouTube finished processing it.".into());
    }
    if processed_at.is_none() {
        return Err("YouTube has not confirmed this video finished processing yet.".into());
    }
    let Some(video_id) = video_id.filter(|value| !value.is_empty()) else {
        return Err("This clip has no YouTube video id on record, so its local file stays.".into());
    };
    let expected = youtube_url(video_id);
    if video_url != Some(expected.as_str()) {
        return Err("The stored YouTube link does not match the video id, so the local file stays.".into());
    }
    if !setting_enabled {
        return Err("Enable “Delete local clips after successful YouTube processing” first.".into());
    }
    Ok(())
}

pub fn start_upload(app: &AppHandle, state: &Arc<AppState>, request: UploadRequest)
    -> Result<UploadOutcome, String> {
    if request.export_ids.is_empty() {
        return Err("Select at least one clip to upload.".into());
    }
    let mut items = Vec::new();
    let mut errors = Vec::new();
    for export_id in &request.export_ids {
        match prepare_one(app, state, export_id, &request) {
            Ok(upload) => items.push(upload),
            Err(message) => errors.push(message),
        }
    }
    Ok(UploadOutcome { items, errors })
}

fn prepare_one(app: &AppHandle, state: &Arc<AppState>, export_id: &str, request: &UploadRequest)
    -> Result<YoutubeUpload, String> {
    let upload = ensure_upload_row(state, export_id)?;
    if matches!(upload.state.as_str(), "uploaded" | "processing" | "succeeded") || upload.video_id.is_some() {
        return Err(format!("“{}” is already on YouTube.", upload.title));
    }
    if matches!(upload.state.as_str(), "uploading" | "preparing") {
        return Err(format!("“{}” is already uploading.", upload.title));
    }
    if state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?
        .youtube_account()?.is_none()
    {
        return Err("Connect your YouTube channel first.".into());
    }
    // The Shorts hashtag is guaranteed on the way out, even after a user edit.
    let description = youtube_metadata::ensure_shorts_hashtags(&upload.description, &upload.tags);
    youtube_metadata::validate_metadata(&upload.title, &description, &upload.tags)?;
    // A Short is square or vertical and at most three minutes. The render is
    // checked before anything is sent, so an upload can never land on YouTube as
    // a normal video while Bread calls it a Short.
    {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        if let Some(problem) = database.export_shorts_facts(export_id)?.as_ref().and_then(shorts_problem) {
            return Err(format!("“{}” cannot be uploaded as a Short: {problem}", upload.title));
        }
    }
    let Some(file) = Path::new(&upload.file_path).exists().then(|| PathBuf::from(&upload.file_path)) else {
        return Err(format!("“{}” has no local file to upload.", upload.title));
    };
    if !managed_roots(app, state).iter().any(|root| is_inside(root, &file)) {
        return Err("That clip is outside Bread's managed folders, so Bread will not upload it.".into());
    }
    // Every Bread upload is public. The stored draft value is overwritten here so
    // a clip drafted by an older build cannot go out unlisted.
    let privacy = "public".to_string();
    let made_for_kids = request.made_for_kids.or(upload.made_for_kids);
    {
        let mut runtime = state.youtube.lock().map_err(|_| "YouTube state is unavailable.".to_string())?;
        if !runtime.active.insert(upload.id.clone()) {
            return Err(format!("“{}” is already queued.", upload.title));
        }
    }
    let result = (|| -> Result<YoutubeUpload, String> {
        let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        database.update_youtube_metadata(
            &upload.id,
            &upload.title,
            &description,
            &serde_json::to_string(&upload.tags).unwrap_or_else(|_| "[]".into()),
            &upload.category_id,
            &privacy,
            made_for_kids,
        )?;
        database.set_youtube_state(&upload.id, "queued", "queued", 0)?;
        database.youtube_upload(&upload.id)?
            .ok_or_else(|| "That publishing record no longer exists.".to_string())
    })();
    let result = match result {
        Ok(value) => value,
        Err(error) => {
            if let Ok(mut runtime) = state.youtube.lock() {
                runtime.active.remove(&upload.id);
            }
            return Err(error);
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    if let Ok(mut runtime) = state.youtube.lock() {
        runtime.cancels.insert(upload.id.clone(), cancel);
    }
    spawn_upload(app.clone(), Arc::clone(state), upload.id.clone());
    Ok(result)
}

fn spawn_upload(app: AppHandle, state: Arc<AppState>, upload_id: String) {
    tauri::async_runtime::spawn(async move {
        let outcome = run_upload(&app, &state, &upload_id).await;
        if let Err((code, message)) = outcome {
            if let Ok(mut database) = state.database.lock() {
                let state_value = if code == "cancelled" { "cancelled" } else { "failed" };
                let _ = database.set_youtube_error(&upload_id, code, &message, state_value);
                if let Ok(Some(upload)) = database.youtube_upload(&upload_id) {
                    let _ = app.emit("youtube-event", json!({
                        "type":"upload-failed",
                        "uploadId":upload.id,
                        "exportId":upload.export_id,
                        "code":code,
                        "message":message,
                    }));
                }
            }
        }
        if let Ok(mut runtime) = state.youtube.lock() {
            runtime.active.remove(&upload_id);
            runtime.cancels.remove(&upload_id);
        }
    });
}

fn cancelled(state: &Arc<AppState>, upload_id: &str) -> bool {
    state.youtube.lock().ok()
        .and_then(|runtime| runtime.cancels.get(upload_id).cloned())
        .map(|flag| flag.load(Ordering::SeqCst))
        .unwrap_or(false)
}

async fn run_upload(app: &AppHandle, state: &Arc<AppState>, upload_id: &str)
    -> Result<(), (&'static str, String)> {
    let upload = {
        let mut database = state.database.lock().map_err(|_| ("upload_failed", "Database lock is unavailable.".to_string()))?;
        database.set_youtube_state(upload_id, "preparing", "preparing", 0).ok();
        database.youtube_upload(upload_id).map_err(|error| ("upload_failed", error))?
            .ok_or_else(|| ("upload_failed", "That publishing record no longer exists.".to_string()))?
    };
    let total = fs::metadata(&upload.file_path).map_err(|_| {
        ("upload_failed", format!("The local file for “{}” is gone. Bread will not upload a missing clip.", upload.title))
    })?.len();
    if total == 0 {
        return Err(("upload_failed", format!("“{}” is empty, so there is nothing to upload.", upload.title)));
    }
    let channel_id = {
        let database = state.database.lock().map_err(|_| ("upload_failed", "Database lock is unavailable.".to_string()))?;
        database.youtube_account().map_err(|error| ("upload_failed", error))?
            .map(|account| account.channel_id)
            .unwrap_or_default()
    };
    let token = access_token(state).await.map_err(|error| (error.code, error.message))?;

    let mut session_url = upload.upload_url.clone();
    let mut offset = upload.bytes_sent.min(total);

    // Resume an earlier session when one is still valid.
    if let Some(url) = session_url.clone().filter(|_| offset > 0) {
        match probe_session(&url, &token, total).await {
            Ok(Probe::Complete(body)) => {
                finish_upload(app, state, upload_id, &body, &channel_id).await?;
                return Ok(());
            }
            Ok(Probe::Offset(next)) => offset = next,
            Err(_) => {
                session_url = None;
                offset = 0;
            }
        }
    }

    if session_url.is_none() {
        let url = initiate_session(&upload, &token, total).await.map_err(|error| (error.code, error.message))?;
        session_url = Some(url.clone());
        offset = 0;
        {
            let mut database = state.database.lock().map_err(|_| ("upload_failed", "Database lock is unavailable.".to_string()))?;
            database.set_youtube_session(upload_id, &url, 0).map_err(|error| ("upload_failed", error))?;
        }
    }
    let session_url = session_url.unwrap_or_default();

    let mut attempts: u32 = 0;
    while offset < total {
        if cancelled(state, upload_id) {
            return Err(("cancelled", "Upload cancelled. The clip stays on this device.".into()));
        }
        let length = UPLOAD_CHUNK.min(total - offset);
        let mut buffer = vec![0u8; length as usize];
        {
            let mut file = fs::File::open(&upload.file_path)
                .map_err(|error| ("upload_failed", format!("The local clip could not be read: {error}")))?;
            use std::io::{Seek, SeekFrom};
            file.seek(SeekFrom::Start(offset)).map_err(|error| ("upload_failed", error.to_string()))?;
            file.read_exact(&mut buffer).map_err(|error| ("upload_failed", error.to_string()))?;
        }
        let request = http()
            .put(&session_url)
            .bearer_auth(&token)
            .header("Content-Length", length.to_string())
            .header("Content-Range", chunk_range(offset, length, total))
            .body(buffer)
            .send()
            .await;
        match request {
            Ok(response) => {
                let status = response.status();
                if status.as_u16() == 308 {
                    let header = response.headers().get("range").and_then(|value| value.to_str().ok()).map(str::to_string);
                    offset = committed_offset(header.as_deref()).unwrap_or(offset + length).min(total);
                } else if status.is_success() {
                    let body: Value = response.json().await.unwrap_or(Value::Null);
                    finish_upload(app, state, upload_id, &body, &channel_id).await?;
                    return Ok(());
                } else {
                    let body: Value = response.json().await.unwrap_or(Value::Null);
                    let error = classify(status.as_u16(), &body);
                    if error.code == "session_expired" {
                        // Only a session that never produced a video id is restarted.
                        let url = initiate_session(&upload, &token, total).await.map_err(|error| (error.code, error.message))?;
                        {
                            let mut database = state.database.lock().map_err(|_| ("upload_failed", "Database lock is unavailable.".to_string()))?;
                            database.set_youtube_session(upload_id, &url, 0).map_err(|error| ("upload_failed", error))?;
                        }
                        return Box::pin(run_upload(app, state, upload_id)).await;
                    }
                    if !error.retryable || attempts >= MAX_ATTEMPTS {
                        return Err((error.code, error.message));
                    }
                    attempts += 1;
                    tokio::time::sleep(retry_delay(attempts, None)).await;
                    continue;
                }
            }
            Err(error) => {
                if attempts >= MAX_ATTEMPTS {
                    return Err(("network", format!("The upload stopped after {MAX_ATTEMPTS} attempts: {error}")));
                }
                attempts += 1;
                tokio::time::sleep(retry_delay(attempts, None)).await;
                continue;
            }
        }
        let progress = ((offset as f64 / total as f64) * 100.0).round().clamp(0.0, 100.0) as u8;
        if let Ok(mut database) = state.database.lock() {
            let _ = database.set_youtube_progress(upload_id, offset, progress);
        }
        emit(app, json!({
            "type":"upload-progress",
            "uploadId":upload_id,
            "exportId":upload.export_id,
            "progress":progress,
            "bytesSent":offset,
            "totalBytes":total,
        }));
    }
    // The last chunk was acknowledged with 308 but the video id has not arrived.
    Err(("upload_failed", "YouTube did not confirm the finished upload. Retry to resume it.".into()))
}

enum Probe {
    Complete(Value),
    Offset(u64),
}

async fn probe_session(url: &str, token: &str, total: u64) -> Result<Probe, ApiError> {
    let response = http()
        .put(url)
        .bearer_auth(token)
        .header("Content-Range", format!("bytes */{total}"))
        .header("Content-Length", "0")
        .body(Vec::new())
        .send()
        .await
        .map_err(|error| ApiError::new("network", format!("The upload session could not be checked: {error}"), true))?;
    let status = response.status();
    if status.as_u16() == 308 {
        let header = response.headers().get("range").and_then(|value| value.to_str().ok()).map(str::to_string);
        return Ok(Probe::Offset(committed_offset(header.as_deref()).unwrap_or(0).min(total)));
    }
    if status.is_success() {
        let body: Value = response.json().await.unwrap_or(Value::Null);
        return Ok(Probe::Complete(body));
    }
    let body: Value = response.json().await.unwrap_or(Value::Null);
    Err(classify(status.as_u16(), &body))
}

/// The metadata half of `videos.insert`, built once so the debug dump and the
/// real request can never disagree.
fn metadata_body(upload: &YoutubeUpload) -> Value {
    let mut status = json!({ "privacyStatus": upload.privacy });
    if let Some(made_for_kids) = upload.made_for_kids {
        status["selfDeclaredMadeForKids"] = json!(made_for_kids);
    }
    json!({
        "snippet": {
            "title": upload.title,
            "description": upload.description,
            "tags": upload.tags,
            "categoryId": upload.category_id,
        },
        "status": status,
    })
}

async fn initiate_session(upload: &YoutubeUpload, token: &str, total: u64) -> Result<String, ApiError> {
    let body = metadata_body(upload);
    let response = http()
        .post(format!("{UPLOAD_ROOT}/videos?uploadType=resumable&part=snippet,status"))
        .bearer_auth(token)
        .header("X-Upload-Content-Length", total.to_string())
        .header("X-Upload-Content-Type", "video/mp4")
        .json(&body)
        .send()
        .await
        .map_err(|error| ApiError::new("network", format!("YouTube could not be reached: {error}"), true))?;
    let status = response.status();
    if !status.is_success() {
        let body: Value = response.json().await.unwrap_or(Value::Null);
        return Err(classify(status.as_u16(), &body));
    }
    response
        .headers()
        .get("location")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
        .ok_or_else(|| ApiError::new("upload_failed", "YouTube did not return an upload session.", false))
}

async fn finish_upload(app: &AppHandle, state: &Arc<AppState>, upload_id: &str, body: &Value, channel_id: &str)
    -> Result<(), (&'static str, String)> {
    let video_id = body.get("id").and_then(Value::as_str)
        .ok_or_else(|| ("upload_failed", "YouTube accepted the upload but returned no video id.".to_string()))?
        .to_string();
    let url = youtube_url(&video_id);
    {
        let mut database = state.database.lock().map_err(|_| ("upload_failed", "Database lock is unavailable.".to_string()))?;
        database.set_youtube_video(upload_id, &video_id, &url, channel_id)
            .map_err(|error| ("upload_failed", error))?;
        let _ = database.bump_youtube_attempts(upload_id);
    }
    let record = state.database.lock().ok()
        .and_then(|database| database.youtube_upload(upload_id).ok())
        .flatten();
    if let Some(upload) = record {
        emit(app, json!({
            "type":"upload-complete",
            "uploadId":upload.id,
            "exportId":upload.export_id,
            "videoId":video_id,
            "videoUrl":url,
        }));
    }
    // Uploaded is not processed: ask YouTube for the real state right away.
    let _ = check_processing(state, upload_id).await;
    Ok(())
}

pub async fn check_processing(state: &Arc<AppState>, upload_id: &str) -> Result<YoutubeUpload, String> {
    let upload = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?
        .youtube_upload(upload_id)?
        .ok_or_else(|| "That upload no longer exists.".to_string())?;
    let video_id = upload.video_id.clone()
        .ok_or_else(|| "This clip has not been uploaded yet.".to_string())?;
    if upload.state == "succeeded" {
        return Ok(upload);
    }
    let token = access_token(state).await.map_err(|error| error.message)?;
    let response = http()
        .get(format!("{API_ROOT}/videos?part=status,processingDetails&id={video_id}"))
        .bearer_auth(&token)
        .send()
        .await
        .map_err(|error| format!("YouTube could not be reached to check processing: {error}"))?;
    let status = response.status();
    let body: Value = response.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(classify(status.as_u16(), &body).message);
    }
    let items = body.get("items").and_then(Value::as_array).cloned().unwrap_or_default();
    let item = items.first().cloned().ok_or_else(|| {
        "YouTube no longer reports this video. Check it in YouTube Studio.".to_string()
    })?;
    let details = item.get("processingDetails").cloned().unwrap_or(Value::Null);
    let processing = details.get("processingStatus").and_then(Value::as_str).unwrap_or("processing");
    let upload_status = item.get("status").and_then(|value| value.get("uploadStatus"))
        .and_then(Value::as_str).unwrap_or("");
    let progress = details.get("processingProgress").and_then(|value| {
        let done = value.get("partsProcessed").and_then(Value::as_i64)?;
        let total = value.get("partsTotal").and_then(Value::as_i64)?;
        (total > 0).then(|| (done * 100 / total).clamp(0, 100))
    });
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    if matches!(upload_status, "failed" | "rejected" | "deleted") {
        let reason = item.get("status").and_then(|value| value.get("failureReason")).and_then(Value::as_str)
            .or_else(|| item.get("status").and_then(|value| value.get("rejectionReason")).and_then(Value::as_str))
            .unwrap_or("YouTube rejected the video.");
        let message = format!("YouTube could not process this video: {reason}. The local file is kept.");
        database.set_youtube_error(upload_id, "processing_failed", &message, "failed")?;
        return database.youtube_upload(upload_id)?.ok_or_else(|| message);
    }
    if processing == "failed" || processing == "terminated" {
        let reason = details.get("processingFailureReason").and_then(Value::as_str)
            .unwrap_or("YouTube stopped processing the video.");
        let message = format!("YouTube processing failed: {reason}. The local file is kept.");
        database.set_youtube_error(upload_id, "processing_failed", &message, "failed")?;
        return database.youtube_upload(upload_id)?.ok_or_else(|| message);
    }
    if processing == "succeeded" || upload_status == "processed" {
        database.set_youtube_succeeded(upload_id)?;
    } else {
        database.set_youtube_processing(upload_id, processing, progress)?;
    }
    database.youtube_upload(upload_id)?.ok_or_else(|| "That upload no longer exists.".to_string())
}

pub fn cancel_upload(state: &Arc<AppState>, upload_id: &str) -> Result<(), String> {
    let mut runtime = state.youtube.lock().map_err(|_| "YouTube state is unavailable.".to_string())?;
    let flag = runtime.cancels.get(upload_id).cloned()
        .ok_or_else(|| "This upload is not running.".to_string())?;
    flag.store(true, Ordering::SeqCst);
    runtime.active.remove(upload_id);
    let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
    database.set_youtube_error(upload_id, "cancelled", "Upload cancelled.", "cancelled")?;
    Ok(())
}

pub fn retry_upload(app: &AppHandle, state: &Arc<AppState>, upload_id: &str) -> Result<YoutubeUpload, String> {
    let upload = {
        let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        let upload = database.youtube_upload(upload_id)?
            .ok_or_else(|| "That upload no longer exists.".to_string())?;
        if upload.video_id.is_some() {
            return Err("This clip already has a YouTube video. Check its processing instead.".into());
        }
        let Some(file) = Path::new(&upload.file_path).exists().then(|| PathBuf::from(&upload.file_path)) else {
            return Err("The local clip was removed, so it cannot be uploaded again.".into());
        };
        if !managed_roots(app, state).iter().any(|root| is_inside(root, &file)) {
            return Err("That clip is outside Bread's managed folders.".into());
        }
        database.set_youtube_state(upload_id, "queued", "queued", 0)?;
        database.youtube_upload(upload_id)?.ok_or_else(|| "That upload no longer exists.".to_string())?
    };
    {
        let mut runtime = state.youtube.lock().map_err(|_| "YouTube state is unavailable.".to_string())?;
        runtime.active.insert(upload.id.clone());
        runtime.cancels.insert(upload.id.clone(), Arc::new(AtomicBool::new(false)));
    }
    spawn_upload(app.clone(), Arc::clone(state), upload.id.clone());
    Ok(upload)
}

// ---------------------------------------------------------------------------
// Cleanup and reporting
// ---------------------------------------------------------------------------

fn export_record(state: &Arc<AppState>, export_id: &str) -> Result<ExportRecord, String> {
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .export_record(export_id)?
        .ok_or_else(|| "That clip record no longer exists.".to_string())
}

pub fn cleanup_clip(app: &AppHandle, state: &Arc<AppState>, upload_id: &str) -> Result<YoutubeUpload, String> {
    let upload = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?
        .youtube_upload(upload_id)?
        .ok_or_else(|| "That upload no longer exists.".to_string())?;
    let preferences = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        settings(&database)?
    };
    cleanup_preconditions(
        &upload.state,
        upload.processed_at.as_deref(),
        upload.video_id.as_deref(),
        upload.video_url.as_deref(),
        preferences.delete_clip_after_processing,
    )?;
    if upload.local_deleted_at.is_some() {
        return Ok(upload);
    }
    let export = export_record(state, &upload.export_id)?;
    let recorded = export.output_path.clone()
        .ok_or_else(|| "This clip has no recorded output path, so Bread will not delete anything.".to_string())?;
    if recorded != upload.file_path {
        return Err("The clip's saved path does not match its publishing record, so nothing was deleted.".into());
    }
    let path = PathBuf::from(&upload.file_path);
    if !path.is_file() {
        return Err("The local clip is already gone.".into());
    }
    if path.extension().and_then(|value| value.to_str()).map(|value| value.to_ascii_lowercase()) != Some("mp4".to_string()) {
        return Err("Bread only removes the MP4 files it rendered.".into());
    }
    let canonical = path.canonicalize().map_err(|_| "The local clip cannot be resolved for deletion.".to_string())?;
    if !managed_roots(app, state).iter().any(|root| is_inside(root, &canonical)) {
        return Err("That file is outside Bread's managed folders, so it will not be deleted.".into());
    }
    let size = fs::metadata(&canonical).map(|meta| meta.len()).unwrap_or(0);
    fs::remove_file(&canonical).map_err(|error| format!("The local clip could not be removed: {error}"))?;
    if canonical.exists() {
        return Err("Windows reported success but the file is still there. Nothing was recorded as removed.".into());
    }
    {
        let mut database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        database.mark_local_deleted(&upload.id, &upload.export_id, size)?;
    }
    emit(app, json!({
        "type":"local-removed",
        "uploadId":upload.id,
        "exportId":upload.export_id,
        "bytes":size,
    }));
    state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?
        .youtube_upload(upload_id)?
        .ok_or_else(|| "That upload no longer exists.".to_string())
}

pub fn cleanup_source(app: &AppHandle, state: &Arc<AppState>, source_id: i64) -> Result<StorageReport, String> {
    let preferences = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        settings(&database)?
    };
    if !preferences.delete_source_after_uploads {
        return Err("Enable “Delete downloaded source after all its clips are uploaded” first.".into());
    }
    {
        if state.workers.lock().map(|workers| !workers.is_empty()).unwrap_or(true) {
            return Err("An analysis is running. Bread keeps the source until it finishes.".into());
        }
        if state.auto.lock().map(|auto| auto.is_some()).unwrap_or(true) {
            return Err("A Get clips job is running. Bread keeps the source until it finishes.".into());
        }
    }
    let (clip_count, succeeded) = state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .source_upload_gate(source_id)?;
    if clip_count == 0 {
        return Err("This recording has no rendered clips, so its source is kept.".into());
    }
    if succeeded < clip_count {
        return Err(format!(
            "{} of {clip_count} clips from this recording are not finished on YouTube yet. The source is kept.",
            clip_count - succeeded
        ));
    }
    let (path, came_from_url) = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        (database.source_path_by_id(source_id)?, database.source_came_from_url(source_id)?)
    };
    if !came_from_url {
        return Err("Bread only removes recordings it downloaded itself.".into());
    }
    let Some(path) = path else { return Err("That recording is not registered.".into()) };
    let file = PathBuf::from(&path);
    if !file.is_file() {
        return Err("The downloaded source is already gone.".into());
    }
    let canonical = file.canonicalize().map_err(|_| "The downloaded source cannot be resolved.".to_string())?;
    let media_root = state.data_dir.join("media");
    if !is_inside(&media_root, &canonical) {
        return Err("That file is outside Bread's managed media folder, so it will not be deleted.".into());
    }
    fs::remove_file(&canonical).map_err(|error| format!("The downloaded source could not be removed: {error}"))?;
    if canonical.exists() {
        return Err("Windows reported success but the source file is still there.".into());
    }
    state.database.lock()
        .map_err(|_| "Database lock is unavailable.".to_string())?
        .mark_source_deleted(source_id)?;
    emit(app, json!({"type":"source-removed","sourceId":source_id}));
    storage_report(app, state)
}

pub fn storage_report(app: &AppHandle, state: &Arc<AppState>) -> Result<StorageReport, String> {
    let (totals, clips, sources_total): (YoutubeStorageTotals, Vec<QueueClip>, i64) = {
        let database = state.database.lock().map_err(|_| "Database lock is unavailable.".to_string())?;
        let totals = database.youtube_storage_totals()?;
        let clips = database.queue_clips(200)?;
        let sources_total = database.connection.query_row("SELECT COUNT(*) FROM sources", [], |row| row.get(0))
            .unwrap_or(0);
        (totals, clips, sources_total)
    };
    let mut total_clip_bytes = 0u64;
    for clip in clips {
        if clip.upload.as_ref().and_then(|upload| upload.local_deleted_at.as_ref()).is_some() {
            continue;
        }
        if let Some(path) = clip.output_path.as_deref() {
            if let Ok(meta) = fs::metadata(path) {
                total_clip_bytes += meta.len();
            }
        }
    }
    let _ = app;
    Ok(StorageReport {
        total_clip_bytes,
        recovered_bytes: totals.recovered_bytes,
        removed_clip_count: totals.removed_clips,
        retained_sources: (sources_total.max(0) as u64).saturating_sub(totals.removed_sources),
        uploaded_clips: totals.uploaded_clips,
        pending_uploads: totals.pending_uploads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn client_ids_must_look_like_google_desktop_credentials() {
        assert!(valid_client_id("1234567890-abcdef.apps.googleusercontent.com"));
        assert!(!valid_client_id("1234567890.apps.googleusercontent.com; rm -rf /"));
        assert!(!valid_client_id("https://evil.example/apps.googleusercontent.com"));
        assert!(!valid_client_id(""));
    }

    #[test]
    fn video_urls_are_built_from_the_api_id_only() {
        assert_eq!(youtube_url("dQw4w9WgXcQ"), "https://www.youtube.com/watch?v=dQw4w9WgXcQ");
    }

    #[test]
    fn chunk_ranges_match_the_resumable_protocol() {
        assert_eq!(chunk_range(0, 8, 20), "bytes 0-7/20");
        assert_eq!(chunk_range(8, 12, 20), "bytes 8-19/20");
    }

    #[test]
    fn committed_offsets_are_read_from_googles_range_header() {
        assert_eq!(committed_offset(Some("bytes=0-1023")), Some(1024));
        assert_eq!(committed_offset(Some("bytes=0-0")), Some(1));
        assert_eq!(committed_offset(None), None);
        assert_eq!(committed_offset(Some("garbage")), None);
    }

    #[test]
    fn backoff_grows_and_respects_retry_after() {
        assert_eq!(retry_delay(0, None), Duration::from_secs(1));
        assert_eq!(retry_delay(3, None), Duration::from_secs(8));
        assert_eq!(retry_delay(1, Some(12)), Duration::from_secs(12));
        assert_eq!(retry_delay(1, Some(9999)), Duration::from_secs(60));
    }

    #[test]
    fn google_errors_are_classified_for_the_user() {
        let quota = json!({"error":{"code":403,"message":"quota","errors":[{"reason":"quotaExceeded"}]}});
        assert_eq!(classify(403, &quota).code, "quota");
        assert!(!classify(403, &quota).retryable);

        let auth = json!({"error":{"code":401,"message":"bad token"}});
        assert_eq!(classify(401, &auth).code, "auth");

        let server = json!({"error":{"code":503,"message":"backend"}});
        assert!(classify(503, &server).retryable);

        let metadata = json!({"error":{"code":400,"message":"invalid title"}});
        assert_eq!(classify(400, &metadata).code, "invalid_metadata");
        assert!(!classify(400, &metadata).retryable);

        // A disabled API is a setup mistake, not an upload failure, and it must
        // not read like the channel refused permission.
        let disabled = json!({"error":{"code":403,"message":"YouTube Data API v3 has not been used in project 1 before or it is disabled. Enable it by visiting https://console.developers.google.com/apis/api/youtube.googleapis.com/overview?project=1 then retry.",
            "errors":[{"reason":"accessNotConfigured"}]}});
        assert_eq!(classify(403, &disabled).code, "api_disabled");
        assert!(classify(403, &disabled).message.contains("YouTube Data API v3"));
        // Google's activation link for the project has to survive into the message.
        assert!(classify(403, &disabled).message
            .contains("https://console.developers.google.com/apis/api/youtube.googleapis.com/overview?project=1"));
        assert!(!classify(403, &disabled).retryable);
    }

    #[test]
    fn consent_page_turns_the_activation_url_into_a_link() {
        let page = consent_page(
            "Enable it at https://console.developers.google.com/apis/api/youtube.googleapis.com/overview?project=1 then retry.",
            false,
        );
        assert!(page.contains("Bread could not finish connecting"));
        assert!(page.contains(
            "<a href=\"https://console.developers.google.com/apis/api/youtube.googleapis.com/overview?project=1\""
        ));
        assert!(!page.contains("&lt;a href"));
    }

    #[test]
    fn shorts_need_a_square_or_vertical_frame_within_three_minutes() {
        let vertical = ShortsFacts { aspect: "vertical".into(), duration_ms: 42_000, width: 1920, height: 1080 };
        assert!(shorts_problem(&vertical).is_none());
        let square = ShortsFacts { aspect: "square".into(), duration_ms: 42_000, width: 1920, height: 1080 };
        assert!(shorts_problem(&square).is_none());
        // An original export of a portrait recording is still a Short.
        let phone = ShortsFacts { aspect: "original".into(), duration_ms: 42_000, width: 1080, height: 1920 };
        assert!(shorts_problem(&phone).is_none());

        let landscape = ShortsFacts { aspect: "original".into(), duration_ms: 42_000, width: 1920, height: 1080 };
        assert!(shorts_problem(&landscape).unwrap().contains("16:9"));

        let long = ShortsFacts { aspect: "vertical".into(), duration_ms: 200_000, width: 1920, height: 1080 };
        assert!(shorts_problem(&long).unwrap().contains("180 s"));
    }

    #[test]
    fn cleanup_requires_a_verified_successful_processing() {
        let url = youtube_url("abc123");
        assert!(cleanup_preconditions("succeeded", Some("2026-01-01T00:00:00Z"), Some("abc123"), Some(&url), true).is_ok());

        // Still uploading.
        assert!(cleanup_preconditions("uploading", None, None, None, true).is_err());
        // Uploaded but not processed.
        assert!(cleanup_preconditions("uploaded", None, Some("abc123"), Some(&url), true).is_err());
        // No remote record.
        assert!(cleanup_preconditions("succeeded", Some("x"), None, None, true).is_err());
        // URL does not match the id.
        assert!(cleanup_preconditions("succeeded", Some("x"), Some("abc123"), Some("https://youtu.be/other"), true).is_err());
        // The user never enabled deletion.
        assert!(cleanup_preconditions("succeeded", Some("x"), Some("abc123"), Some(&url), false).is_err());
    }

    #[test]
    fn managed_paths_cannot_escape_their_root() {
        let root = std::env::temp_dir().join("bread-paths-test");
        let inside = root.join("clip.mp4");
        let outside = std::env::temp_dir().join("bread-elsewhere").join("clip.mp4");
        fs::create_dir_all(inside.parent().unwrap()).ok();
        fs::create_dir_all(outside.parent().unwrap()).ok();
        fs::write(&inside, b"x").ok();
        fs::write(&outside, b"x").ok();
        assert!(is_inside(&root, &inside));
        assert!(!is_inside(&root, &outside));
        // A sibling with a shared prefix must not pass.
        assert!(!is_inside(&root, &std::env::temp_dir().join("bread-paths-test-evil").join("clip.mp4")));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(std::env::temp_dir().join("bread-elsewhere"));
    }

    #[test]
    fn query_parsing_keeps_state_and_code() {
        let values = parse_query("code=4%2F0Ab&state=abc123&scope=x");
        assert_eq!(values.get("code").map(String::as_str), Some("4/0Ab"));
        assert_eq!(values.get("state").map(String::as_str), Some("abc123"));
    }

    #[test]
    fn default_settings_publish_publicly_and_never_delete_files() {
        let settings = YoutubeSettings::default();
        assert_eq!(settings.default_privacy, "public");
        assert!(settings.require_review);
        assert!(!settings.delete_clip_after_processing);
        assert!(!settings.delete_source_after_uploads);
    }
}
