//! Optional AI analysis with selectable providers.
//!
//! Bread's deterministic pipeline prepares the media; the user's chosen provider
//! judges the prepared evidence. This module owns provider profiles, the active
//! selection, per-profile credentials (Windows Credential Manager), capability
//! probes and the worker process. Providers live in the Python worker behind one
//! adapter contract, so nothing here authenticates against a specific API and no
//! provider is hard-coded into the analysis engine.
//!
//! Keys never reach the frontend, the database, a log line or a command line:
//! each profile's key is read only to start a worker and written to its stdin.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter};

use crate::workers::{spawn_line_reader, spawn_stderr_reader};
use crate::{credentials, logic, resolve_ai_worker, resolve_python, storage::Database, AppState};

pub const CAP_TEXT: &str = "TEXT_INPUT";
pub const CAP_IMAGE: &str = "IMAGE_INPUT";
pub const CAP_VIDEO: &str = "NATIVE_VIDEO_INPUT";
pub const CAP_AUDIO: &str = "AUDIO_INPUT";
pub const CAP_STRUCTURED: &str = "STRUCTURED_JSON";
pub const CAP_FUNCTIONS: &str = "FUNCTION_CALLING";

pub const MODE_NATIVE_VIDEO: &str = "native_video";
pub const MODE_SAMPLED_FRAMES: &str = "sampled_frames";
pub const MODE_TEXT_ASSISTED: &str = "text_assisted";

const GEMINI_BASE: &str = "https://generativelanguage.googleapis.com";
const GROQ_BASE: &str = "https://api.groq.com/openai/v1";
const OLLAMA_BASE: &str = "http://127.0.0.1:11434/v1";
const GEMINI_MODELS: [&str; 4] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
];

/// Groq's documented catalog. Capabilities are declared per model and are never
/// inferred from "it accepts an OpenAI-compatible request".
pub const GROQ_CATALOG: [(&str, &[&str], u32, &str); 3] = [
    (
        "openai/gpt-oss-120b",
        &[CAP_TEXT, CAP_STRUCTURED],
        0,
        "Text-only reasoning: transcripts and local detector evidence, no video or images.",
    ),
    (
        "openai/gpt-oss-20b",
        &[CAP_TEXT, CAP_STRUCTURED],
        0,
        "Text-only reasoning, selectable where Groq serves it.",
    ),
    (
        "qwen/qwen3.8-27b",
        &[CAP_TEXT, CAP_IMAGE, CAP_STRUCTURED],
        3,
        "Groq's documented vision model: up to three images per request. Bread sends sampled frames, not a video file.",
    ),
];

const KNOWN_CAPABILITIES: [&str; 6] = [
    CAP_TEXT, CAP_IMAGE, CAP_VIDEO, CAP_AUDIO, CAP_STRUCTURED, CAP_FUNCTIONS,
];
const ERROR_STATUSES: [&str; 6] = [
    "auth_failed", "model_unavailable", "rate_limited", "network_error",
    "provider_error", "connecting",
];

const AI_IDLE_TIMEOUT: Duration = Duration::from_secs(5 * 60);
const AI_MAX_RUNTIME: Duration = Duration::from_secs(45 * 60);
const PROBE_TIMEOUT: Duration = Duration::from_secs(240);
const LOCK_UNAVAILABLE: &str = "Database lock is unavailable.";

pub struct ActiveAi {
    pub job_id: String,
    stdin: ChildStdin,
    pid: u32,
    cancelling: Arc<AtomicBool>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderProfile {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub protocol: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub verified_capabilities: Vec<String>,
    #[serde(default)]
    pub max_images: u32,
    #[serde(default)]
    pub reasoning_model: Option<String>,
    #[serde(default = "default_input_mode")]
    pub input_mode: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub last_tested_at: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    /// Computed from the Credential Manager; never persisted as a secret.
    #[serde(default)]
    pub has_key: bool,
}

fn default_input_mode() -> String {
    "auto".to_string()
}

fn default_profiles() -> Vec<ProviderProfile> {
    vec![
        ProviderProfile {
            id: "gemini-default".into(),
            name: "Gemini".into(),
            kind: "gemini".into(),
            base_url: GEMINI_BASE.into(),
            model: "gemini-3.8-flash".into(),
            protocol: "gemini_native".into(),
            capabilities: vec![
                CAP_TEXT.into(), CAP_IMAGE.into(), CAP_VIDEO.into(),
                CAP_STRUCTURED.into(),
            ],
            verified_capabilities: Vec::new(),
            max_images: 8,
            reasoning_model: None,
            input_mode: default_input_mode(),
            status: "not_configured".into(),
            last_tested_at: None,
            last_error: None,
            has_key: false,
        },
        ProviderProfile {
            id: "groq-default".into(),
            name: "Groq".into(),
            kind: "groq".into(),
            base_url: GROQ_BASE.into(),
            model: "openai/gpt-oss-120b".into(),
            protocol: "chat_completions".into(),
            capabilities: vec![CAP_TEXT.into(), CAP_STRUCTURED.into()],
            verified_capabilities: Vec::new(),
            max_images: 0,
            reasoning_model: None,
            input_mode: default_input_mode(),
            status: "not_configured".into(),
            last_tested_at: None,
            last_error: None,
            has_key: false,
        },
    ]
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AiState {
    pub profiles: Vec<ProviderProfile>,
    pub active_id: Option<String>,
    pub enabled: bool,
    pub max_windows: u32,
    pub frames_per_window: u32,
    pub max_clips: u32,
    pub clip_seconds: u32,
    pub sensitivity: u32,
    pub game_category: String,
    pub include_events: Vec<String>,
    pub exclude_events: Vec<String>,
    pub custom_instructions: String,
    pub event_types: Value,
    pub consent_accepted: bool,
    pub consent_provider: Option<String>,
    pub privacy_note: String,
    pub privacy_provider: Option<String>,
    pub privacy_mode: Option<String>,
    pub privacy_sends: Vec<String>,
    pub privacy_documentation: Option<String>,
    pub catalog: Value,
    pub ready: bool,
    pub ready_reason: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveAiSettings {
    pub enabled: bool,
    pub max_windows: u32,
    pub frames_per_window: u32,
    pub consent_accepted: bool,
    #[serde(default)]
    pub max_clips: Option<u32>,
    #[serde(default)]
    pub clip_seconds: Option<u32>,
    #[serde(default)]
    pub sensitivity: Option<u32>,
    #[serde(default)]
    pub game_category: Option<String>,
    #[serde(default)]
    pub include_events: Option<Vec<String>>,
    #[serde(default)]
    pub exclude_events: Option<Vec<String>>,
    #[serde(default)]
    pub custom_instructions: Option<String>,
}

#[derive(Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ProbeResult {
    pub ok: bool,
    pub probe: String,
    pub provider: String,
    pub model: String,
    pub message: String,
    pub latency_ms: Option<u64>,
    pub capabilities: Vec<String>,
    pub status: String,
    pub code: Option<String>,
}

struct AiConfig {
    profiles: Vec<ProviderProfile>,
    active_id: Option<String>,
    enabled: bool,
    max_windows: u32,
    frames_per_window: u32,
    max_clips: u32,
    clip_seconds: u32,
    sensitivity: u32,
    game_category: String,
    include_events: Vec<String>,
    exclude_events: Vec<String>,
    custom_instructions: String,
    consent: bool,
    consent_provider: Option<String>,
}

/// Event tokens the detector can return, shared with the prompt and the UI.
pub const EVENT_TYPES: [(&str, &str); 12] = [
    ("goal", "Goal"),
    ("point", "Point scored"),
    ("round_win", "Round win"),
    ("clutch", "Clutch play"),
    ("skilled_play", "Skilled play"),
    ("unexpected_death", "Unexpected death"),
    ("funny_moment", "Funny moment"),
    ("reaction", "Reaction"),
    ("chase", "Chase"),
    ("fail", "Failed attempt"),
    ("other", "Highlight"),
    ("none", "No highlight"),
];

fn clean_events(values: Vec<String>) -> Vec<String> {
    let mut cleaned: Vec<String> = Vec::new();
    for value in values {
        let token = value.trim().to_ascii_lowercase();
        if token != "none"
            && EVENT_TYPES.iter().any(|(name, _)| *name == token)
            && !cleaned.contains(&token)
        {
            cleaned.push(token);
        }
    }
    cleaned
}

impl AiConfig {
    fn load(database: &Database) -> Result<Self, String> {
        let flag = |key: &str| -> Result<bool, String> {
            Ok(database.setting(key)?.is_some_and(|value| value == "1"))
        };
        let mut profiles = match database.setting("ai.providers")? {
            Some(raw) => serde_json::from_str::<Vec<ProviderProfile>>(&raw)
                .unwrap_or_else(|_| default_profiles()),
            None => default_profiles(),
        };
        if profiles.is_empty() {
            profiles = default_profiles();
        }
        // A pre-0.5 install stored one Gemini key under the old target. Copy it
        // to the Gemini profile's own target so the upgrade keeps working.
        if let Ok(Some(legacy)) = credentials::legacy_gemini_key() {
            if let Some(gemini) = profiles.iter().find(|profile| profile.kind == "gemini") {
                if !credentials::has(&gemini.id)
                    && credentials::store(&gemini.id, &legacy).is_ok()
                {
                    let _ = credentials::delete_legacy_gemini_key();
                }
            }
        }
        let active_id = database
            .setting("ai.activeProvider")?
            .filter(|id| !id.is_empty() && profiles.iter().any(|profile| &profile.id == id))
            .or_else(|| profiles.first().map(|profile| profile.id.clone()));
        Ok(Self {
            profiles,
            active_id,
            enabled: flag("ai.enabled")?,
            max_windows: database
                .setting("ai.maxWindows")?
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(6)
                .clamp(1, 12),
            frames_per_window: database
                .setting("ai.framesPerWindow")?
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(3)
                .clamp(1, 8),
            max_clips: database
                .setting("ai.maxClips")?
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(5)
                .clamp(1, 20),
            clip_seconds: database
                .setting("ai.clipSeconds")?
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(20)
                .clamp(3, 60),
            sensitivity: database
                .setting("ai.sensitivity")?
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(1)
                .min(2),
            game_category: database.setting("ai.gameCategory")?.unwrap_or_default(),
            include_events: clean_events(
                database
                    .setting("ai.includeEvents")?
                    .unwrap_or_default()
                    .split(',')
                    .map(str::to_string)
                    .collect(),
            ),
            exclude_events: clean_events(
                database
                    .setting("ai.excludeEvents")?
                    .unwrap_or_default()
                    .split(',')
                    .map(str::to_string)
                    .collect(),
            ),
            custom_instructions: database
                .setting("ai.customInstructions")?
                .unwrap_or_default(),
            consent: flag("ai.consent")?,
            consent_provider: database.setting("ai.consentProvider")?,
        })
    }

    fn active(&self) -> Option<&ProviderProfile> {
        self.active_id
            .as_ref()
            .and_then(|id| self.profiles.iter().find(|profile| &profile.id == id))
    }

    fn persist(&self, database: &mut Database) -> Result<(), String> {
        let mut stored = self.profiles.clone();
        for profile in stored.iter_mut() {
            profile.has_key = false;
        }
        database.set_setting(
            "ai.providers",
            &serde_json::to_string(&stored).map_err(|error| error.to_string())?,
        )?;
        database.set_setting(
            "ai.activeProvider",
            self.active_id.as_deref().unwrap_or(""),
        )?;
        database.set_setting("ai.enabled", if self.enabled { "1" } else { "0" })?;
        database.set_setting("ai.maxWindows", &self.max_windows.to_string())?;
        database.set_setting("ai.framesPerWindow", &self.frames_per_window.to_string())?;
        database.set_setting("ai.maxClips", &self.max_clips.to_string())?;
        database.set_setting("ai.clipSeconds", &self.clip_seconds.to_string())?;
        database.set_setting("ai.sensitivity", &self.sensitivity.to_string())?;
        database.set_setting("ai.gameCategory", self.game_category.trim())?;
        database.set_setting("ai.includeEvents", &self.include_events.join(","))?;
        database.set_setting("ai.excludeEvents", &self.exclude_events.join(","))?;
        database.set_setting("ai.customInstructions", self.custom_instructions.trim())?;
        database.set_setting("ai.consent", if self.consent { "1" } else { "0" })?;
        database.set_setting(
            "ai.consentProvider",
            self.consent_provider.as_deref().unwrap_or(""),
        )
    }
}

fn load_config(state: &Arc<AppState>) -> Result<AiConfig, String> {
    let database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
    AiConfig::load(&database)
}

fn with_config<F>(state: &Arc<AppState>, change: F) -> Result<AiState, String>
where
    F: FnOnce(&mut AiConfig) -> Result<(), String>,
{
    let mut database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
    let mut config = AiConfig::load(&database)?;
    change(&mut config)?;
    config.persist(&mut database)?;
    drop(database);
    snapshot(state)
}

fn normalize_capabilities(values: &[String]) -> Vec<String> {
    let mut cleaned: Vec<String> = Vec::new();
    for value in values {
        let upper = value.trim().to_ascii_uppercase();
        if KNOWN_CAPABILITIES.contains(&upper.as_str()) && !cleaned.contains(&upper) {
            cleaned.push(upper);
        }
    }
    cleaned
}

fn is_local_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://localhost")
        || lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://[::1]")
}

/// A loopback provider (Ollama) is keyless by design. Anything else must have
/// a key: local convenience never loosens a cloud provider's authentication.
fn profile_needs_key(profile: &ProviderProfile) -> bool {
    !is_local_url(&profile.base_url)
}

fn valid_profile_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
}

fn default_base(kind: &str) -> &'static str {
    match kind {
        "gemini" => GEMINI_BASE,
        "groq" => GROQ_BASE,
        "ollama" => OLLAMA_BASE,
        _ => "",
    }
}

fn default_capabilities(kind: &str) -> Vec<String> {
    match kind {
        "gemini" => vec![
            CAP_TEXT.into(), CAP_IMAGE.into(), CAP_VIDEO.into(), CAP_STRUCTURED.into(),
        ],
        // A local vision model is the whole point of this kind, but the server
        // still has to confirm vision before Bread sends a frame.
        "ollama" => vec![CAP_TEXT.into(), CAP_IMAGE.into(), CAP_STRUCTURED.into()],
        _ => vec![CAP_TEXT.into(), CAP_STRUCTURED.into()],
    }
}

/// Validate a user-edited profile. Never trust the frontend's capabilities.
fn sanitize_profile(mut profile: ProviderProfile) -> Result<ProviderProfile, String> {
    profile.name = profile.name.trim().to_string();
    if profile.name.is_empty() || profile.name.chars().count() > 64 {
        return Err("Give this provider a name of 1 to 64 characters.".into());
    }
    profile.kind = profile.kind.trim().to_ascii_lowercase();
    if !matches!(profile.kind.as_str(), "gemini" | "groq" | "ollama" | "custom") {
        return Err(
            "Choose a supported provider type: Gemini, Groq, Ollama (local) or Custom OpenAI-compatible."
                .into(),
        );
    }

    if profile.id.trim().is_empty() {
        profile.id = logic::new_ai_id();
    }
    if !valid_profile_id(&profile.id) {
        return Err("The provider profile id is not valid.".into());
    }
    profile.base_url = profile.base_url.trim().trim_end_matches('/').to_string();
    if profile.base_url.is_empty() {
        profile.base_url = default_base(&profile.kind).to_string();
    }
    if profile.base_url.is_empty() {
        return Err("Enter the provider's base URL, for example https://api.example.com/v1.".into());
    }
    if !(profile.base_url.starts_with("https://") || is_local_url(&profile.base_url)) {
        return Err("Provider URLs must use https://. http:// is only allowed for a local endpoint on this machine.".into());
    }
    profile.model = profile.model.trim().to_string();
    if profile.model.is_empty() || profile.model.len() > 128
        || profile.model.chars().any(char::is_whitespace)
    {
        return Err("Enter one model ID (1 to 128 characters, no spaces).".into());
    }
    profile.protocol = match profile.kind.as_str() {
        "gemini" => "gemini_native".to_string(),
        _ => {
            let protocol = profile.protocol.trim().to_ascii_lowercase();
            if matches!(protocol.as_str(), "chat_completions" | "responses") {
                protocol
            } else {
                "chat_completions".to_string()
            }
        }
    };
    profile.capabilities = normalize_capabilities(&profile.capabilities);
    if profile.capabilities.is_empty() {
        profile.capabilities = default_capabilities(&profile.kind);
    }
    profile.verified_capabilities = normalize_capabilities(&profile.verified_capabilities);
    profile.verified_capabilities
        .retain(|capability| profile.capabilities.contains(capability));
    profile.max_images = profile.max_images.min(8);
    if !profile.capabilities.contains(&CAP_IMAGE.to_string()) {
        profile.max_images = 0;
    } else if profile.max_images == 0 {
        profile.max_images = 3;
    }
    profile.reasoning_model = profile
        .reasoning_model
        .take()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    if let Some(model) = profile.reasoning_model.as_ref() {
        if model.len() > 128 || model.chars().any(char::is_whitespace) {
            return Err("The reasoning model ID must not contain spaces.".into());
        }
    }
    profile.input_mode = profile.input_mode.trim().to_ascii_lowercase();
    if !matches!(
        profile.input_mode.as_str(),
        "auto" | MODE_NATIVE_VIDEO | MODE_SAMPLED_FRAMES | MODE_TEXT_ASSISTED
    ) {
        profile.input_mode = default_input_mode();
    }
    Ok(profile)
}

fn derive_status(profile: &ProviderProfile) -> String {
    if profile_needs_key(profile) && !profile.has_key {
        return "not_configured".into();
    }
    if ERROR_STATUSES.contains(&profile.status.as_str()) {
        return profile.status.clone();
    }
    if profile.verified_capabilities.iter().any(|value| value == CAP_VIDEO) {
        return "video_ready".into();
    }
    if profile.verified_capabilities.iter().any(|value| value == CAP_IMAGE) {
        return "image_ready".into();
    }
    if profile.verified_capabilities.iter().any(|value| value == CAP_TEXT) {
        return "text_ready".into();
    }
    "key_saved_untested".into()
}

/// Resolve the analysis mode from *verified* capabilities. A declared but
/// untested modality is never used: the provider has to pass the matching test
/// first, and no mode is ever silently substituted for another.
fn resolved_mode(profile: &ProviderProfile) -> Result<&'static str, String> {
    let verified = |capability: &str| {
        profile.verified_capabilities.iter().any(|value| value == capability)
    };
    let missing = |what: &str| {
        format!(
            "Test {what} for {} ({}) first: a capability is only used once it has passed its own test.",
            profile.name, profile.model
        )
    };
    match profile.input_mode.as_str() {
        MODE_NATIVE_VIDEO => {
            if verified(CAP_VIDEO) {
                Ok(MODE_NATIVE_VIDEO)
            } else {
                Err(missing("native video"))
            }
        }
        MODE_SAMPLED_FRAMES => {
            if verified(CAP_IMAGE) {
                Ok(MODE_SAMPLED_FRAMES)
            } else {
                Err(missing("sampled images"))
            }
        }
        MODE_TEXT_ASSISTED => {
            if verified(CAP_TEXT) {
                Ok(MODE_TEXT_ASSISTED)
            } else {
                Err(missing("text generation"))
            }
        }
        _ => {
            if verified(CAP_VIDEO) {
                Ok(MODE_NATIVE_VIDEO)
            } else if verified(CAP_IMAGE) {
                Ok(MODE_SAMPLED_FRAMES)
            } else if verified(CAP_TEXT) {
                Ok(MODE_TEXT_ASSISTED)
            } else {
                Err(missing("text generation"))
            }
        }
    }
}

fn mode_label(mode: &str) -> &'static str {
    match mode {
        MODE_NATIVE_VIDEO => "Native video analysis",
        MODE_SAMPLED_FRAMES => "Sampled-frame visual analysis",
        _ => "Text-assisted analysis",
    }
}

fn privacy_sends(profile: &ProviderProfile, mode: &str) -> Vec<String> {
    if !profile_needs_key(profile) {
        return vec![
            format!(
                "Sampled frames are read from your recording on this device and sent only to the local server at {}.",
                profile.base_url
            ),
            "Nothing is uploaded to the internet and no account is used.".to_string(),
            "If the local server stops, Bread reports it as unavailable and never substitutes a cloud provider."
                .to_string(),
        ];
    }
    match mode {
        MODE_NATIVE_VIDEO => vec![
            "One short video segment per reviewed window is uploaded to the provider."
                .to_string(),
            "The rest of your recording is never uploaded.".to_string(),
        ],
        MODE_SAMPLED_FRAMES => vec![
            format!(
                "Up to {} still frames per reviewed window are sent to the provider.",
                profile.max_images.max(1)
            ),
            "Timestamps, the local transcript excerpt and detector evidence are included."
                .to_string(),
            "This is sampled-frame analysis, not continuous video understanding.".to_string(),
        ],
        _ => vec![
            "No video or images leave this device.".to_string(),
            "The local transcript excerpt, timestamps and detector evidence are sent."
                .to_string(),
        ],
    }
}

fn privacy_note(profile: &ProviderProfile, mode: &str) -> String {
    if !profile_needs_key(profile) {
        return format!(
            "On-device analysis: {} ({}) runs at {} and nothing leaves this machine. This run uses {}. The local server must be running; Bread never switches to a cloud provider on its own.",
            profile.name,
            profile.model,
            profile.base_url,
            mode_label(mode).to_lowercase()
        );
    }
    format!(
        "Cloud analysis sends only the prepared evidence Bread selects to {} ({}) using {}. This run uses {}. Your provider's own terms, retention policy and quota apply; this is not a free service. Bread's local analysis always works without it.",
        profile.name,
        profile.base_url,
        profile.model,
        mode_label(mode).to_lowercase()
    )
}

fn documentation_url(kind: &str) -> Option<&'static str> {
    match kind {
        "gemini" => Some("https://ai.google.dev/gemini-api/docs"),
        "groq" => Some("https://console.groq.com/docs/overview"),
        "ollama" => Some("https://docs.ollama.com/api"),
        _ => None,
    }
}

fn catalog() -> Value {
    let gemini_models = GEMINI_MODELS
        .iter()
        .map(|model| {
            json!({
                "id": model,
                "capabilities": [CAP_TEXT, CAP_IMAGE, CAP_VIDEO, CAP_STRUCTURED],
                "maxImages": 8,
                "note": "Native video: Bread uploads one short segment per window. Video access also depends on the account tier.",
            })
        })
        .collect::<Vec<_>>();
    let groq_models = GROQ_CATALOG
        .iter()
        .map(|(id, capabilities, max_images, note)| {
            json!({
                "id": id,
                "capabilities": capabilities,
                "maxImages": max_images,
                "note": note,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "capabilities": {
            CAP_TEXT: "Text reasoning",
            CAP_IMAGE: "Sampled images",
            CAP_VIDEO: "Native video",
            CAP_AUDIO: "Audio input",
            CAP_STRUCTURED: "Structured JSON",
            CAP_FUNCTIONS: "Function calling",
        },
        "kinds": [
            {
                "kind": "gemini",
                "label": "Google Gemini",
                "protocols": ["gemini_native"],
                "baseUrl": GEMINI_BASE,
                "capabilities": [CAP_TEXT, CAP_IMAGE, CAP_VIDEO, CAP_STRUCTURED],
                "models": gemini_models,
                "documentation": documentation_url("gemini"),
            },
            {
                "kind": "groq",
                "label": "Groq",
                "protocols": ["chat_completions"],
                "baseUrl": GROQ_BASE,
                "capabilities": [CAP_TEXT, CAP_IMAGE, CAP_STRUCTURED],
                "models": groq_models,
                "documentation": documentation_url("groq"),
            },
            {
                "kind": "ollama",
                "label": "Ollama (local)",
                "protocols": ["chat_completions"],
                "baseUrl": OLLAMA_BASE,
                "capabilities": [CAP_TEXT, CAP_IMAGE, CAP_STRUCTURED],
                "models": Vec::<Value>::new(),
                "requiresKey": false,
                "note": "Runs on this machine: no account, no key, nothing uploaded. Model capabilities are read from the Ollama server, so a text-only model is never treated as vision-capable.",
                "documentation": "https://docs.ollama.com/api",
            },
            {
                "kind": "custom",
                "label": "Custom OpenAI-compatible",
                "protocols": ["chat_completions", "responses"],
                "baseUrl": "",
                "capabilities": [CAP_TEXT, CAP_IMAGE, CAP_STRUCTURED],
                "models": [],
                "documentation": Value::Null,
            },
        ],
        "inputModes": {
            MODE_NATIVE_VIDEO: {"label": mode_label(MODE_NATIVE_VIDEO), "requires": CAP_VIDEO},
            MODE_SAMPLED_FRAMES: {"label": mode_label(MODE_SAMPLED_FRAMES), "requires": CAP_IMAGE},
            MODE_TEXT_ASSISTED: {"label": mode_label(MODE_TEXT_ASSISTED), "requires": CAP_TEXT},
        },
    })
}

fn ready_reason(config: &AiConfig, active: Option<&ProviderProfile>) -> Option<String> {
    let Some(profile) = active else {
        return Some("Add and select an AI provider first.".into());
    };
    if profile.kind.is_empty() {
        return Some("Choose an AI provider first.".into());
    }
    if profile_needs_key(profile) && !profile.has_key {
        return Some(format!("Save an API key for {} first.", profile.name));
    }
    if let Err(error) = resolved_mode(profile) {
        return Some(error);
    }
    if !config.enabled {
        return Some("Turn on cloud analysis for this provider.".into());
    }
    if profile_needs_key(profile)
        && !(config.consent && config.consent_provider.as_deref() == Some(profile.id.as_str()))
    {
        return Some("Accept the privacy notice for this provider.".into());
    }
    None
}

pub fn snapshot(state: &Arc<AppState>) -> Result<AiState, String> {
    let config = load_config(state)?;
    let profiles = config
        .profiles
        .iter()
        .cloned()
        .map(|mut profile| {
            profile.has_key = credentials::has(&profile.id);
            profile.status = derive_status(&profile);
            profile
        })
        .collect::<Vec<_>>();
    let active = config
        .active_id
        .as_ref()
        .and_then(|id| profiles.iter().find(|profile| &profile.id == id))
        .cloned();
    let mode = active.as_ref().and_then(|profile| resolved_mode(profile).ok());
    let ready_reason = ready_reason(&config, active.as_ref());
    Ok(AiState {
        profiles,
        active_id: config.active_id.clone(),
        enabled: config.enabled,
        max_windows: config.max_windows,
        frames_per_window: config.frames_per_window,
        consent_accepted: (active.as_ref().is_some_and(|profile| !profile_needs_key(profile)))
            || (config.consent
                && config.consent_provider.as_deref() == config.active_id.as_deref()),
        consent_provider: config.consent_provider.clone(),
        privacy_note: active
            .as_ref()
            .map(|profile| privacy_note(profile, mode.unwrap_or(MODE_TEXT_ASSISTED)))
            .unwrap_or_else(|| {
                "Cloud analysis is optional. Choose a provider, add your own API key and accept the privacy notice. Bread's local analysis always works without it.".to_string()
            }),
        privacy_provider: active.as_ref().map(|profile| profile.name.clone()),
        privacy_mode: mode.map(|value| value.to_string()),
        privacy_sends: active
            .as_ref()
            .map(|profile| privacy_sends(profile, mode.unwrap_or(MODE_TEXT_ASSISTED)))
            .unwrap_or_default(),
        privacy_documentation: active
            .as_ref()
            .and_then(|profile| documentation_url(&profile.kind))
            .map(str::to_string),
        catalog: catalog(),
        max_clips: config.max_clips,
        clip_seconds: config.clip_seconds,
        sensitivity: config.sensitivity,
        game_category: config.game_category.clone(),
        include_events: config.include_events.clone(),
        exclude_events: config.exclude_events.clone(),
        custom_instructions: config.custom_instructions.clone(),
        event_types: EVENT_TYPES
            .iter()
            .filter(|(token, _)| *token != "none")
            .map(|(token, label)| json!({"id": token, "label": label}))
            .collect(),
        ready: ready_reason.is_none(),
        ready_reason,
    })
}

pub fn save_provider(
    state: &Arc<AppState>,
    mut profile: ProviderProfile,
) -> Result<AiState, String> {
    profile = sanitize_profile(profile)?;
    let id = profile.id.clone();
    let has_key = credentials::has(&id);
    profile.has_key = false;
    profile.verified_capabilities.clear();
    profile.last_tested_at = None;
    profile.last_error = None;
    profile.status = if has_key {
        "key_saved_untested".into()
    } else {
        "not_configured".into()
    };
    with_config(state, move |config| {
        match config.profiles.iter_mut().find(|item| item.id == id) {
            Some(existing) => *existing = profile,
            None => config.profiles.push(profile),
        }
        if config.active_id.is_none() {
            config.active_id = Some(id);
        }
        Ok(())
    })
}

pub fn delete_provider(state: &Arc<AppState>, id: &str) -> Result<AiState, String> {
    credentials::delete(id)?;
    let id = id.to_string();
    with_config(state, move |config| {
        let before = config.profiles.len();
        config.profiles.retain(|profile| profile.id != id);
        if before == config.profiles.len() {
            return Err("That provider profile no longer exists.".into());
        }
        if config.active_id.as_deref() == Some(id.as_str()) {
            config.active_id = config.profiles.first().map(|profile| profile.id.clone());
        }
        if config.consent_provider.as_deref() == Some(id.as_str()) {
            config.consent = false;
            config.consent_provider = None;
        }
        Ok(())
    })
}

pub fn set_active_provider(state: &Arc<AppState>, id: &str) -> Result<AiState, String> {
    let id = id.to_string();
    with_config(state, move |config| {
        if !config.profiles.iter().any(|profile| profile.id == id) {
            return Err("That provider profile no longer exists.".into());
        }
        config.active_id = Some(id);
        Ok(())
    })
}

pub fn store_key(state: &Arc<AppState>, id: &str, key: &str) -> Result<AiState, String> {
    if !valid_profile_id(id) {
        return Err("That provider profile id is not valid.".into());
    }
    let exists = {
        let config = load_config(state)?;
        config.profiles.iter().any(|profile| profile.id == id)
    };
    if !exists {
        return Err("That provider profile no longer exists.".into());
    }
    credentials::store(id, key)?;
    // Read the key back: a save is only reported once the Credential Manager
    // returns the same value.
    let stored = credentials::load(id)?
        .ok_or_else(|| "The API key could not be read back from the Windows Credential Manager.".to_string())?;
    if stored != key.trim() {
        return Err("The API key did not survive the Credential Manager read-back check.".into());
    }
    let id = id.to_string();
    with_config(state, move |config| {
        if let Some(profile) = config.profiles.iter_mut().find(|profile| profile.id == id) {
            // A saved key is not a connection. Capabilities must be probed again.
            profile.verified_capabilities.clear();
            profile.status = "key_saved_untested".into();
            profile.last_error = None;
            profile.last_tested_at = None;
        }
        Ok(())
    })
}

pub fn clear_key(state: &Arc<AppState>, id: &str) -> Result<AiState, String> {
    credentials::delete(id)?;
    let id = id.to_string();
    with_config(state, move |config| {
        if let Some(profile) = config.profiles.iter_mut().find(|profile| profile.id == id) {
            profile.verified_capabilities.clear();
            profile.status = "not_configured".into();
            profile.last_error = None;
            profile.last_tested_at = None;
        }
        if config.consent_provider.as_deref() == Some(id.as_str()) {
            config.consent = false;
            config.consent_provider = None;
        }
        Ok(())
    })
}

pub fn save_settings(state: &Arc<AppState>, request: SaveAiSettings) -> Result<AiState, String> {
    with_config(state, move |config| {
        let local = config
            .active()
            .map(|profile| !profile_needs_key(profile))
            .unwrap_or(false);
        if request.enabled && !request.consent_accepted && !local {
            return Err(
                "Accept the privacy notice for the selected provider before enabling cloud analysis."
                    .into(),
            );
        }
        if request.consent_accepted && config.active_id.is_none() {
            return Err("Choose a provider before accepting its privacy notice.".into());
        }
        config.enabled = request.enabled;
        config.max_windows = request.max_windows.clamp(1, 12);
        config.frames_per_window = request.frames_per_window.clamp(1, 8);
        if let Some(value) = request.max_clips {
            config.max_clips = value.clamp(1, 20);
        }
        if let Some(value) = request.clip_seconds {
            config.clip_seconds = value.clamp(3, 60);
        }
        if let Some(value) = request.sensitivity {
            config.sensitivity = value.min(2);
        }
        if let Some(value) = request.game_category {
            config.game_category = value.trim().chars().take(80).collect();
        }
        if let Some(value) = request.include_events {
            config.include_events = clean_events(value);
        }
        if let Some(value) = request.exclude_events {
            config.exclude_events = clean_events(value);
        }
        if let Some(value) = request.custom_instructions {
            config.custom_instructions = value.trim().chars().take(400).collect();
        }
        config.consent = request.consent_accepted;
        config.consent_provider = if request.consent_accepted {
            config.active_id.clone()
        } else {
            None
        };
        Ok(())
    })
}

/// Build the Python worker command with the isolated, headless environment.
fn worker_command(app: &AppHandle, args: &[String]) -> Result<Command, String> {
    let worker = resolve_ai_worker(app)?;
    let (python, python_args) = resolve_python()?;
    let mut command = Command::new(python);
    command
        .args(python_args)
        .arg(worker)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONDONTWRITEBYTECODE", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    Ok(command)
}

/// Hand the key to the worker over stdin: never an argument, environment or file.
fn send_key(child: &mut Child, key: &str) -> Result<ChildStdin, String> {
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Could not open the AI worker control channel.".to_string())?;
    let line = json!({ "apiKey": key }).to_string();
    stdin
        .write_all(line.as_bytes())
        .and_then(|_| stdin.write_all(b"\n"))
        .and_then(|_| stdin.flush())
        .map_err(|error| format!("Could not send the API key to the AI worker: {error}"))?;
    Ok(stdin)
}

fn provider_payload(profile: &ProviderProfile) -> Value {
    json!({
        "id": profile.id,
        "name": profile.name,
        "kind": profile.kind,
        "baseUrl": profile.base_url,
        "model": profile.model,
        "protocol": profile.protocol,
        "capabilities": profile.capabilities,
        "maxImages": profile.max_images,
        "reasoningModel": profile.reasoning_model,
    })
}

/// Run the worker once and return its first JSONL event.
fn run_worker_event(
    app: &AppHandle,
    args: &[String],
    key: &str,
    timeout: Duration,
) -> Result<Value, String> {
    let mut command = worker_command(app, args)?;
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start the AI worker: {error}"))?;
    let _stdin = send_key(&mut child, key)?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Could not read the AI worker output.".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Could not read AI worker diagnostics.".to_string())?;
    let stderr_thread = spawn_stderr_reader(stderr);
    let (sender, receiver) = mpsc::sync_channel(4);
    spawn_line_reader(stdout, sender, "AI worker");
    let deadline = Instant::now() + timeout;
    let mut result: Option<Value> = None;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok(Ok(line)) = receiver.recv_timeout(remaining) else {
            break;
        };
        let Ok(event) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        result = Some(event);
        break;
    }
    let _ = child.kill();
    let _ = child.wait();
    drop(receiver);
    let diagnostics = stderr_thread.join().unwrap_or_default();
    result.ok_or_else(|| {
        if diagnostics.trim().is_empty() {
            "The AI worker did not answer in time. Check your connection and try again."
                .to_string()
        } else {
            format!("The AI worker stopped: {}", diagnostics.trim())
        }
    })
}

/// The stored key, or an empty string for a keyless loopback provider.
fn provider_key(profile: &ProviderProfile) -> Result<String, String> {
    if !profile_needs_key(profile) {
        return Ok(credentials::load(&profile.id)?.unwrap_or_default());
    }
    credentials::load(&profile.id)?.ok_or_else(|| {
        format!("Save an API key for {} first.", profile.name)
    })
}

fn session_path(state: &Arc<AppState>) -> Result<PathBuf, String> {
    let directory = state.data_dir.join("ai-requests");
    fs::create_dir_all(&directory)
        .map_err(|error| format!("Could not prepare the AI session file: {error}"))?;
    Ok(directory.join(format!("session-{}.json", logic::new_ai_id())))
}

pub fn probe(
    app: &AppHandle,
    state: &Arc<AppState>,
    id: &str,
    probe: &str,
) -> Result<ProbeResult, String> {
    let probe = probe.trim().to_ascii_lowercase();
    if !matches!(probe.as_str(), "text" | "image" | "video") {
        return Err("Choose a text, image or video capability test.".into());
    }
    let profile = {
        let config = load_config(state)?;
        config
            .profiles
            .iter()
            .find(|profile| profile.id == id)
            .cloned()
            .ok_or_else(|| "That provider profile no longer exists.".to_string())?
    };
    let key = provider_key(&profile)?;
    let path = session_path(state)?;
    fs::write(
        &path,
        serde_json::to_vec(&json!({
            "provider": provider_payload(&profile),
            "probe": probe,
        }))
        .map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("Could not write the provider test: {error}"))?;

    let args = vec![
        "--session".to_string(),
        path.to_string_lossy().to_string(),
        "--probe".to_string(),
        probe.clone(),
    ];
    let outcome = run_worker_event(app, &args, &key, PROBE_TIMEOUT);
    let _ = fs::remove_file(&path);

    let event = match outcome {
        Ok(event) => event,
        Err(message) => {
            persist_probe_failure(state, &profile.id, "network_error", &message)?;
            return Ok(ProbeResult {
                ok: false,
                probe,
                provider: profile.name,
                model: profile.model,
                message,
                code: Some("network_error".into()),
                status: "network_error".into(),
                ..Default::default()
            });
        }
    };

    let ok = event.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let message = event
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or(if ok {
            "The capability test succeeded."
        } else {
            "The provider rejected the test."
        })
        .to_string();
    if ok {
        let capabilities = event
            .get("capabilities")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let status = persist_probe_success(state, &profile.id, &capabilities)?;
        Ok(ProbeResult {
            ok: true,
            probe,
            provider: profile.name,
            model: event
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&profile.model)
                .to_string(),
            message,
            latency_ms: event.get("latencyMs").and_then(Value::as_u64),
            capabilities,
            status,
            code: None,
        })
    } else {
        let code = event
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("provider_error")
            .to_string();
        let status = probe_status(&code);
        persist_probe_failure(state, &profile.id, status, &message)?;
        Ok(ProbeResult {
            ok: false,
            probe,
            provider: profile.name,
            model: profile.model,
            message,
            latency_ms: event.get("latencyMs").and_then(Value::as_u64),
            capabilities: Vec::new(),
            status: status.to_string(),
            code: Some(code),
        })
    }
}

fn probe_status(code: &str) -> &'static str {
    match code {
        "invalid_key" | "missing_key" => "auth_failed",
        "model_unavailable" | "image_limit" => "model_unavailable",
        "rate_limited" => "rate_limited",
        "network_error" => "network_error",
        _ => "provider_error",
    }
}

fn persist_probe_success(
    state: &Arc<AppState>,
    id: &str,
    capabilities: &[String],
) -> Result<String, String> {
    let mut stored_status = String::new();
    {
        let mut database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
        let mut config = AiConfig::load(&database)?;
        if let Some(profile) = config.profiles.iter_mut().find(|profile| profile.id == id) {
            for capability in normalize_capabilities(capabilities) {
                if !profile.verified_capabilities.contains(&capability) {
                    profile.verified_capabilities.push(capability);
                }
            }
            profile.last_tested_at = Some(now_iso());
            profile.last_error = None;
            profile.has_key = true;
            profile.status = if profile.verified_capabilities.iter().any(|value| value == CAP_VIDEO) {
                "video_ready".into()
            } else if profile.verified_capabilities.iter().any(|value| value == CAP_IMAGE) {
                "image_ready".into()
            } else if profile.verified_capabilities.iter().any(|value| value == CAP_TEXT) {
                "text_ready".into()
            } else {
                "key_saved_untested".into()
            };
            stored_status = profile.status.clone();
        }
        config.persist(&mut database)?;
    }
    Ok(stored_status)
}

fn persist_probe_failure(
    state: &Arc<AppState>,
    id: &str,
    status: &str,
    message: &str,
) -> Result<(), String> {
    let mut database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
    let mut config = AiConfig::load(&database)?;
    if let Some(profile) = config.profiles.iter_mut().find(|profile| profile.id == id) {
        profile.status = status.to_string();
        profile.last_error = Some(message.chars().take(400).collect());
        profile.last_tested_at = Some(now_iso());
    }
    config.persist(&mut database)
}

fn now_iso() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{seconds}")
}

pub fn discover_models(
    app: &AppHandle,
    state: &Arc<AppState>,
    id: &str,
) -> Result<Vec<String>, String> {
    let profile = {
        let config = load_config(state)?;
        config
            .profiles
            .iter()
            .find(|profile| profile.id == id)
            .cloned()
            .ok_or_else(|| "That provider profile no longer exists.".to_string())?
    };
    let key = provider_key(&profile)?;
    let path = session_path(state)?;
    fs::write(
        &path,
        serde_json::to_vec(&json!({ "provider": provider_payload(&profile) }))
            .map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("Could not write the model request: {error}"))?;
    let args = vec![
        "--session".to_string(),
        path.to_string_lossy().to_string(),
        "--models".to_string(),
    ];
    let outcome = run_worker_event(app, &args, &key, PROBE_TIMEOUT);
    let _ = fs::remove_file(&path);
    let event = outcome?;
    if !event.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return Err(event
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("The provider did not return a model list.")
            .to_string());
    }
    Ok(event
        .get("models")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .take(500)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default())
}

pub fn start(app: &AppHandle, state: &Arc<AppState>, job_id: &str) -> Result<(), String> {
    let config = load_config(state)?;
    let profile = config
        .active()
        .cloned()
        .ok_or_else(|| "Choose an AI provider in AI Providers first.".to_string())?;
    if profile_needs_key(&profile) && !credentials::has(&profile.id) {
        return Err(format!("Save an API key for {} first.", profile.name));
    }
    if !config.enabled {
        return Err("Cloud AI analysis is turned off. Enable it in AI Providers.".into());
    }
    if !(config.consent && config.consent_provider.as_deref() == Some(profile.id.as_str())) {
        return Err(
            "Accept this provider's privacy notice before sending any evidence.".into(),
        );
    }
    let mode = resolved_mode(&profile)?;
    let key = provider_key(&profile)?;
    {
        let running = state.ai.lock().map_err(|_| "AI lock is unavailable.".to_string())?;
        if running.is_some() {
            return Err("An AI analysis is already running. Wait for it to finish.".into());
        }
    }
    let (job, candidates) = {
        let database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
        let job = database
            .job_source(job_id)?
            .ok_or_else(|| "This analysis is no longer available.".to_string())?;
        if job.status != "completed" {
            return Err("Finish the local analysis before running AI analysis.".into());
        }
        (job, database.candidates(job_id)?)
    };
    if candidates.is_empty() {
        return Err("There are no local candidates to review. Run the analysis again.".into());
    }
    let batch_id = logic::new_ai_id();
    let request_dir = state.data_dir.join("ai-requests");
    fs::create_dir_all(&request_dir)
        .map_err(|error| format!("Could not prepare the AI request: {error}"))?;
    let request_path = request_dir.join(format!("{batch_id}.json"));
    let request = json!({
        "jobId": job_id,
        "batchId": batch_id,
        "source": job.path,
        "durationMs": job.duration_ms.max(0),
        "enabled": true,
        "provider": provider_payload(&profile),
        "inputMode": mode,
        "reasoningModel": profile.reasoning_model,
        "model": profile.model,
        "transcript": job.transcript,
        "ai": {
            "max_windows": config.max_windows,
            "frames_per_window": config.frames_per_window,
            "max_retries": 2,
            "max_clips": config.max_clips,
            "min_clip_seconds": (config.clip_seconds as f64 / 3.0).max(2.0),
            "max_clip_seconds": config.clip_seconds as f64,
            "sensitivity": config.sensitivity,
            "game_category": config.game_category,
            "include_events": config.include_events,
            "exclude_events": config.exclude_events,
            "custom_instructions": config.custom_instructions,
        },
        "candidates": candidates.iter().map(|candidate| json!({
            "id": candidate.id,
            "startMs": candidate.start_ms,
            "peakMs": candidate.peak_ms,
            "endMs": candidate.end_ms,
            "score": candidate.score,
            "signals": candidate.signals,
            "explanation": candidate.explanation,
        })).collect::<Vec<_>>(),
    });
    fs::write(&request_path, serde_json::to_vec(&request).map_err(|error| error.to_string())?)
        .map_err(|error| format!("Could not write the AI request: {error}"))?;

    let args = vec!["--request".to_string(), request_path.to_string_lossy().to_string()];
    let mut command = match worker_command(app, &args) {
        Ok(command) => command,
        Err(error) => {
            let _ = fs::remove_file(&request_path);
            return Err(error);
        }
    };
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&request_path);
            return Err(format!("Could not start the AI worker: {error}"));
        }
    };
    let stdin = send_key(&mut child, &key)?;
    let stdout = child.stdout.take().ok_or_else(|| "Could not read AI progress.".to_string())?;
    let stderr = child.stderr.take().ok_or_else(|| "Could not read AI diagnostics.".to_string())?;
    let cancelling = Arc::new(AtomicBool::new(false));
    let pid = child.id();
    {
        let mut slot = state.ai.lock().map_err(|_| "AI lock is unavailable.".to_string())?;
        if slot.is_some() {
            let _ = child.kill();
            let _ = fs::remove_file(&request_path);
            return Err("Another AI analysis started first.".into());
        }
        *slot = Some(ActiveAi {
            job_id: job_id.to_string(),
            stdin,
            pid,
            cancelling: Arc::clone(&cancelling),
        });
    }
    {
        let mut database = state.database.lock().map_err(|_| LOCK_UNAVAILABLE.to_string())?;
        database.set_job_ai_status(
            job_id,
            "running",
            Some(&format!(
                "Reviewing candidate windows with {} · {} ({})",
                profile.name,
                profile.model,
                mode_label(mode)
            )),
            Some(&profile.model),
            Some(0),
            Some(&profile.name),
            Some(mode),
        )?;
    }
    let app_thread = app.clone();
    let state_thread = Arc::clone(state);
    let thread_job = job_id.to_string();
    let provider_name = profile.name.clone();
    thread::spawn(move || {
        monitor(
            app_thread, state_thread, thread_job, provider_name, child, stdout, stderr,
            cancelling, request_path,
        );
    });
    Ok(())
}

pub fn cancel(state: &Arc<AppState>, job_id: &str) -> Result<(), String> {
    let pid = {
        let mut slot = state.ai.lock().map_err(|_| "AI lock is unavailable.".to_string())?;
        let active = slot.as_mut().ok_or_else(|| "No AI analysis is running.".to_string())?;
        if active.job_id != job_id {
            return Err("No AI analysis is running for this analysis.".to_string());
        }
        active.cancelling.store(true, Ordering::SeqCst);
        serde_json::to_writer(&mut active.stdin, &json!({ "command": "cancel" }))
            .map_err(|error| format!("Could not cancel AI analysis: {error}"))?;
        active
            .stdin
            .write_all(b"\n")
            .and_then(|_| active.stdin.flush())
            .map_err(|error| format!("Could not cancel AI analysis: {error}"))?;
        active.pid
    };
    let state_clone = Arc::clone(state);
    let job = job_id.to_string();
    thread::spawn(move || {
        thread::sleep(Duration::from_secs(6));
        let still_running = state_clone
            .ai
            .lock()
            .ok()
            .map(|slot| slot.as_ref().is_some_and(|active| active.job_id == job))
            .unwrap_or(false);
        if still_running {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn monitor(
    app: AppHandle,
    state: Arc<AppState>,
    job_id: String,
    provider_name: String,
    mut child: Child,
    stdout: impl Read + Send + 'static,
    stderr: impl Read + Send + 'static,
    cancelling: Arc<AtomicBool>,
    request_path: PathBuf,
) {
    let (sender, receiver) = mpsc::sync_channel(64);
    spawn_line_reader(stdout, sender, "AI worker");
    let stderr_thread = spawn_stderr_reader(stderr);

    let mut terminal = false;
    let mut failure: Option<String> = None;
    let deadline = Instant::now() + AI_MAX_RUNTIME;
    let mut last_activity = Instant::now();
    loop {
        let remaining = AI_IDLE_TIMEOUT
            .saturating_sub(last_activity.elapsed())
            .min(deadline.saturating_duration_since(Instant::now()));
        let output = match receiver.recv_timeout(remaining) {
            Ok(output) => output,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                failure = Some(if last_activity.elapsed() >= AI_IDLE_TIMEOUT {
                    "AI analysis stopped responding. Local results are unchanged.".to_string()
                } else {
                    "AI analysis exceeded the time limit. Local results are unchanged.".to_string()
                });
                let _ = child.kill();
                break;
            }
        };
        let Ok(line) = output else {
            failure = output.err();
            let _ = child.kill();
            break;
        };
        last_activity = Instant::now();
        let Ok(event) = serde_json::from_slice::<Value>(&line) else {
            failure = Some("The AI worker sent invalid data.".to_string());
            let _ = child.kill();
            break;
        };
        if event.get("jobId").and_then(Value::as_str) != Some(job_id.as_str()) {
            failure = Some("The AI worker reported an unexpected analysis.".to_string());
            let _ = child.kill();
            break;
        }
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
        if let Ok(mut database) = state.database.lock() {
            let _ = apply_event(&mut database, &job_id, kind, &event);
        }
        terminal |= matches!(kind, "ai_complete" | "error");
        let _ = app.emit("ai-event", event);
    }

    drop(receiver);
    let _ = child.wait();
    let diagnostics = stderr_thread.join().unwrap_or_default();
    let cancelled = cancelling.load(Ordering::SeqCst);
    if !terminal {
        let message = failure.unwrap_or_else(|| {
            if cancelled {
                "AI analysis was stopped. Local results are unchanged.".to_string()
            } else if diagnostics.trim().is_empty() {
                "AI analysis stopped before finishing. Local results are unchanged.".to_string()
            } else {
                format!("AI analysis stopped: {}", diagnostics.trim())
            }
        });
        if let Ok(mut database) = state.database.lock() {
            let status = if cancelled { "cancelled" } else { "failed" };
            let _ = database.set_job_ai_status(
                &job_id, status, Some(&message), None, None, Some(&provider_name), None,
            );
        }
        let event = json!({
            "type": "ai_complete",
            "jobId": job_id,
            "cancelled": cancelled,
            "failed": 0,
            "assessed": 0,
            "message": message,
        });
        let _ = app.emit("ai-event", event);
    }
    if let Ok(mut slot) = state.ai.lock() {
        if slot.as_ref().is_some_and(|active| active.job_id == job_id) {
            *slot = None;
        }
    }
    let _ = fs::remove_file(&request_path);
}

fn apply_event(database: &mut Database, job_id: &str, kind: &str, event: &Value) -> Result<(), String> {
    match kind {
        "ai_started" => {
            let total = event.get("total").and_then(Value::as_i64);
            let model = event.get("model").and_then(Value::as_str);
            let provider = event.get("provider").and_then(Value::as_str);
            let mode = event.get("inputMode").and_then(Value::as_str);
            let label = event.get("inputModeLabel").and_then(Value::as_str)
                .unwrap_or("AI analysis");
            let message = format!(
                "Reviewing {} window(s) with {} · {} ({})",
                total.unwrap_or(0),
                provider.unwrap_or("the provider"),
                model.unwrap_or("the model"),
                label
            );
            database.set_job_ai_status(
                job_id, "running", Some(&message), model, total, provider, mode,
            )?;
        }
        "ai_item" => {
            if let Some(item) = event.get("item") {
                if item.get("rejected").and_then(Value::as_bool).unwrap_or(false) {
                    database.record_ai_failure(job_id, item)?;
                } else {
                    database.apply_ai_item(job_id, item)?;
                }
            }
        }
        "ai_complete" => {
            let cancelled = event.get("cancelled").and_then(Value::as_bool).unwrap_or(false);
            let rate_limited = event.get("rateLimited").and_then(Value::as_bool).unwrap_or(false);
            let assessed = event.get("assessed").and_then(Value::as_i64).unwrap_or(0);
            let failed = event.get("failed").and_then(Value::as_i64).unwrap_or(0);
            let rejected = event.get("rejected").and_then(Value::as_i64).unwrap_or(0);
            let total = event.get("total").and_then(Value::as_i64);
            let model = event.get("model").and_then(Value::as_str);
            let provider = event.get("provider").and_then(Value::as_str);
            let mode = event.get("inputMode").and_then(Value::as_str);
            let provider_label = provider.unwrap_or("The selected provider");
            let message = event.get("message").and_then(Value::as_str).map(str::to_string);
            let (status, summary) = if cancelled {
                ("cancelled", message.unwrap_or_else(|| {
                    "AI analysis was stopped. Local results are unchanged.".to_string()
                }))
            } else if rate_limited {
                ("rate_limited", message.unwrap_or_else(|| {
                    format!(
                        "{provider_label} rate-limited this run. Wait for the quota to reset; local results are unchanged."
                    )
                }))
            } else if assessed == 0 {
                ("failed", message.unwrap_or_else(|| {
                    format!(
                        "{provider_label} returned no usable assessments. Nothing was marked as AI-reviewed."
                    )
                }))
            } else if failed > 0 {
                ("completed", message.unwrap_or_else(|| {
                    format!(
                        "{provider_label} reviewed {assessed} of {} window(s); {failed} failed and {rejected} rejected. Failed windows are not AI-assessed.",
                        total.unwrap_or(assessed)
                    )
                }))
            } else {
                ("completed", message.unwrap_or_else(|| {
                    format!(
                        "{provider_label} reviewed {assessed} of {} window(s)",
                        total.unwrap_or(assessed)
                    )
                }))
            };
            database.set_job_ai_status(
                job_id, status, Some(&summary), model, total, provider, mode,
            )?;
        }
        "error" => {
            let provider = event.get("provider").and_then(Value::as_str);
            let message = event
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("AI analysis failed. Local results are unchanged.");
            database.set_job_ai_status(
                job_id, "failed", Some(message), None, None, provider, None,
            )?;
        }
        _ => {}
    }
    Ok(())
}
