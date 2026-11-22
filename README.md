# Bread — local stream analyzer

Bread analyzes local gaming recordings, returns ranked timestamp suggestions, and turns any of them into a true full-screen 9:16 MP4 for YouTube Shorts, TikTok, or Instagram Reels. It accepts local MP4, MKV, and WebM files and does not download platform streams. Media stays on the device unless the user explicitly enables the optional AI analysis and chooses a provider; only the prepared evidence Bread selects leaves the device.

## Architecture

- **Desktop:** Tauri 2, React 19, TypeScript strict mode, and Vite.
- **Native core:** Rust owns file inspection, worker lifecycle, job events, and SQLite persistence.
- **Analysis:** a separate Python JSONL worker uses FFmpeg for streaming audio extraction and low-rate video sampling. NumPy acceleration is optional; the worker still runs without it.
- **Optional AI analysis:** a third Python worker (`worker/ai_worker.py`) reviews a bounded set of already-detected windows with the provider the user selects. Gemini, Groq and any OpenAI-compatible endpoint are adapters behind one contract; it is opt-in, needs the user's own API key, and never replaces local analysis. Each provider profile has its own key in the Windows Credential Manager, handed to the worker over its stdin pipe.
- **Persistence:** versioned SQLite migrations store sources, job state, the pinned analysis config, analysis version, candidates, evidence, explanations, exported clip paths, and AI assessments with their provider, model and input mode in the app's local data directory.

The frontend stays responsive while Rust reads worker events on a background thread. The worker does not write logs to its JSONL output; diagnostics go to stderr. A recording is referenced by path and is never copied or modified.

## What works

- Import and inspect local MP4/MKV/WebM recordings with FFprobe.
- Persist imported source metadata and deduplicate by canonical file path.
- Analyze every audio track at 16 kHz in one-second windows with a 60-second long baseline, an 8-second short baseline, energy gating, timbre-change gating, and a per-track summary.
- Detect visual activity at 1 fps and 160×90 using motion and histogram-change features against a local baseline. Strong visual evidence alone can create a candidate, so silent gameplay is eligible.
- Fuse audio, visual, VAD speech, and transcript-reaction evidence; coalesce duplicate track observations; attach a reaction only to the nearest event; clamp, merge, and rank candidates by score with a minimum separation.
- Return start, peak, and end timestamps. The peak is the strongest evidence sample; the clip window adds 15 seconds before and 10 seconds after the evidence cluster, capped at 45 seconds.
- Show live worker stages/progress, cancel an analysis, view results, and reopen saved analysis history.
- Export each detected segment as an MP4 in `Downloads/<source video name>/` with a descriptive filename.
- Open one highlight, or a batch of selected highlights, in the Short-form Studio and render a new short-form MP4 (see below).
- Optionally review the ranked windows with a provider and model you choose for semantic labels (goal, clutch, funny moment, menu-only) and a second ranking signal (see [Optional AI analysis](#optional-ai-analysis-multiple-providers)).
- Recover unfinished jobs as failed after an app restart.

The score is a transparent ranking aid, not a probability of a true highlight. Visual-only candidates must clear a magnitude gate, and audio-only candidates need a stronger anomaly than fused audio-plus-visual evidence.

## Short-form Studio

Selecting **Create short** on a candidate, or ticking **Add to batch** on several and choosing **Shape N shorts**, opens the Short-form Studio on that analysis. The studio plays the original recording with the chosen composition, keeps the detected peak inside the clip, and renders a new MP4 without modifying the source.

- **Output presets:** Reels / Shorts 1080 × 1920 (default), Square 1080 × 1080, and Original resolution.
- **Presentation modes:**
  - **Fill screen** (default) crops the sides and scales the result so gameplay covers the whole 9:16 canvas. This is the mode that produces a real Reels/Shorts composition from landscape gameplay.
  - **Preserve full** keeps every edge of the source frame — minimap, kill feed, HUD, and scoreboard included — inside the portrait canvas, over a blurred and darkened cover of the same footage. It is a letterboxed composition, not a full-screen one, and it is no longer the default.
  - **Original** preserves the source shape inside the canvas with a dark background.
- **Crop guidance:** horizontal and vertical sliders, Left/Center/Right shortcuts, and a source map that dims everything the crop discards while a badge reports the kept pixel size and the percentage of the source frame retained. The map and the preview share the same geometry module as the renderer, so what the studio shows is what FFmpeg encodes.
- **Boundaries:** start and end sliders clamp the clip to 1–180 seconds, keep the detected peak inside the window, and show the detected window plus the current selection on a timeline. **Reset** returns to the detected boundaries. The clip is never silently truncated.
- **Captions (optional):** burned in only from the saved local Faster-Whisper words/segments, grouped into at most two lines with real timestamps. The toggle is disabled when the analysis has no transcript, and a missing speech model never blocks export.
- **Export:** single or batch (up to 50 clips), a chosen output folder (default `Downloads/Bread Shorts/<source video name>/`), CRF 14–28, live per-clip progress, cancellation, retry for failed/cancelled items, and Open/Show folder for finished files. Rendered files are written as a hidden partial and renamed on success, so a cancelled or failed export never leaves a broken MP4.

The preview and the renderer share one geometry implementation, mirrored in `src/ui/framing.ts` and `worker/bread_worker/framing.py`; the TypeScript mirror is checked against the Python version across 216 preset/mode/crop/source combinations with zero mismatches.

Rendering runs in `worker/export_worker.py` (a second Python process, separate from analysis) and shells out to FFmpeg with libx264 `veryfast`, `-pix_fmt yuv420p`, AAC audio when the source has it, `+faststart`, and passthrough frame timing. Every job is persisted in the `clip_exports` table (migration `003_shortform_exports.sql`) with its source, candidate, original and adjusted timestamps, preset, mode, crop, caption flag, CRF, output path, and status.

If the selected AI provider supplied a visual focus point for a candidate, the studio offers a **Use AI framing** button that pre-fills the crop position. It is a suggestion: it never overwrites a framing choice by itself, and there is no per-frame subject tracking.

## Measured verification

These are local measurements, not a calibrated accuracy claim. The full procedure and limitations are in [worker/EVALUATION.md](worker/EVALUATION.md).

- **Real gameplay, silent audio:** `1026.mp4` (36.73 s, 1920×1080, 30 fps, Rocket League). Before the detector changes it returned **0 candidates**. The packaged Bread build returned **1 candidate**: start **18.000 s**, peak **35.000 s**, end **36.733 s**, score **31/100**, signal `visual_activity` only. Frame re-review on 2026-11-22 put the goal explosion at **~33.0–34.5 s** (strongest ~33.5–34.0 s) and the tab-out to a YouTube video at **~34.75 s**. The candidate window therefore contains the goal, but the selected peak is on the tab-out, not the goal; the peak is roughly **1.0–1.3 s late** and outside the goal interval. This is a localization failure on an otherwise recalled moment, not evidence of accurate peak detection, and no precision/recall or F1 figure is claimed from this one sample.
- **Desktop wall time (packaged re-run, 2026-11-22):** the persisted analysis job spanned **9.65 s**; the default Reels export took **4.91 s**; job creation to finished export was **17.66 s**. Audio and speech were correctly reported as skipped because the AAC track is digitally silent. An earlier v0.4 run reported 5.18 s import-to-results with a 4.72 s job interval; the current build was slower on this machine, so treat those as separate measurements.
- **Packaged speech path:** a 12 s synthetic clip with spoken “Oh my god, that was insane!” and a visual flash produced one candidate at score 100 with `Audio Anomaly`, `Speech Reaction`, and `Visual Activity`; the explanation included the transcribed reaction. Wall time was 3.87 s. This verifies Silero VAD and the local Faster-Whisper model inside the real desktop app, not only in Python.
- **Synthetic long recording:** the 3-hour 160×90/1 fps file with a known audio+visual event at 90:00 completed in **32.2 s** (335× real time), returned one candidate with **0 ms peak error**, and sampled **80.6 MiB** peak RSS for Python plus children. This is a low-complexity synthetic result, not a real-game accuracy claim. Run `python worker/tests/benchmark_synthetic.py` to repeat it.
- **Short-form rendering (v0.3):** `1026.mp4` (1920×1080, 30 fps, AAC) rendered from the detected candidate at 25.0–36.6 s in five configurations — Vertical full frame, Vertical crop at both horizontal extremes, Square crop, and Original. Every output was probed: H.264, `yuv420p`, 30/1 fps, AAC 44.1 kHz stereo, duration **11.600 s** (matching the requested range to the millisecond), at 1080×1920, 1080×1080, and 1920×1080 respectively. Extracted frames confirmed Full frame preserves both horizontal edges and the full HUD over a blurred cover, the two crop extremes show opposite sides of the frame without stretching, and Original keeps the native 16:9 framing. Render wall time was 2.0–10.1 s per 11.6 s clip on CPU.
- **Reels preset matrix (v0.4):** the release renderer produced nine real files from the default fill-screen preset — 1920×1080@30 gameplay, 1280×720@60 gameplay, 2560×1440@60, 2560×1600@30, 1280×720@60 with no audio track, 576×1024@30 portrait, a right-shifted crop of the 1080p source, a preserve-full comparison, and a 1080×1080 square crop. Every portrait output probed as **1080×1920**, H.264, `yuv420p`, display aspect `9:16`, rotation metadata absent, frame rate matching the source (30/1 or 60/1), AAC stereo/1-channel audio where the source had it and **no audio stream** for the silent source, `moov` before `mdat` (fast-start), and a duration matching the requested range. Extracted frames show gameplay filling the whole canvas with no blur bands, and the left/right crop extremes showing opposite sides of the HUD.
- **Packaged Reels export (2026-11-22, re-verified 19:30 and 19:36):** the packaged Bread 0.4.0 release (isolated data directory) imported `1026.mp4` (1920×1080, 30 fps, AAC), analyzed it in **8.70 s**, and opened Studio. Its initial state was **Reels / Shorts · 1080 × 1920 · 9:16** with **Fill screen** selected; the framing window reported **KEPT 608×1080 · 32% OF FRAME**. Two consecutive exports took **10.83 s** each: the default center crop and a right-edge crop (`crop_x=1`) chosen through the Studio shortcut. FFprobe on both: **1080×1920**, display aspect **9:16**, H.264 High, `yuv420p`, **30/1 fps**, 562 frames, **18.733 s** video and audio, AAC stereo 44.1 kHz, `moov` before `mdat`, and **no rotation metadata**. The center file was 29,270,181 bytes and the right-edge file 24,924,999 bytes; extracted frames show the center crop full-bleed and the right crop visibly shifted to the right edge of the HUD, so the selected crop reaches FFmpeg. Both files decode with `ffmpeg -f null` without errors. The `clip_exports` rows recorded `aspect=vertical`, `mode=crop`, `crop_x=0.5` and `crop_x=1`, status `completed`. After the 9:16 preset-label rebuild, a third export from the new installer took **6.52 s** and probed identically (1080×1920, 30 fps, 18.733 s, 29,270,181 bytes).
- **Real Gemini API call (v0.4):** with a user-supplied key and `gemini-3.8-flash`, the cloud worker uploaded a 22 s 720p segment cut from `1026.mp4`, received a schema-valid assessment, converted its segment-relative peak to an absolute timestamp, and deleted the uploaded file before reporting the result. The model returned `is_highlight: false`, `interest_score: 20` and the reason *"The player scores a basic aerial shot in Rocket League custom training before immediately tabbing out to the desktop."* — a semantic judgment that the moment is practice, not a match highlight, which the deterministic detector cannot express. One window took **95 s** wall time including retries; the free tier is rate-limited, which is why windows per run are capped and configurable. These are real requests, not mocks.
- **Local vs Gemini detection (v0.4, real API):** the local detector returned **39 candidates** across 11.6 minutes of real gameplay — on speech-heavy footage it clearly over-fires, which is the motivation for the cloud layer. Its three strongest candidates scored **96, 95 and 90**, so the ranking could not tell them apart. Gemini reviewed those three windows and returned: `skilled_play` at 376 s (interest 68), `skilled_play` at 660 s (interest 58), and **not a highlight** for the 96-point local candidate at 538 s (*"disconnected moments featuring a brief defeat followed by a cut to character selection and casual combat"*). Fused ranking therefore reordered the list from `96, 95, 90` to `84, 77, 43` — the semantically weak moment drops below both real combos, and the two highlights gain generated titles ("Skilled play — The player executes a special combo…") and focus points. The run used 3 windows in **395 s** including retries (15 HTTP requests), which is why the window budget is configurable and capped. This is a single-recording observation, not a labelled precision/recall benchmark: there is no ground-truth annotation for this footage, and a different game or presenter will score differently.
- **API key check (v0.4, real API):** `--test-connection` with the user's own key reached `models/gemini-3.8-flash` in **358 ms** and answered `ok`, using one metadata request and uploading nothing. Re-running it exposed two protocol bugs that the earlier worker-only probes could not see — progress events omitted the job id the host requires for every event, and the test event passed `ok` twice and crashed the worker so the app reported a timeout. Both are fixed, covered by worker tests, and included in the rebuilt installer.
- **Multi-provider engine (v0.5, mocked):** the provider layer is covered by mocked transports. The suite exercises bearer auth, 401/403/404/429/5xx, timeouts, malformed JSON, image limits, model discovery, capability honesty, provider switching, cancellation and credential redaction, and the worker is tested at subprocess level for a missing request, a missing key and a missing provider. **No live Groq or custom-provider account was tested.** Gemini native video was tested with a real key in v0.4 (above), and the packaged app's Credential Manager read/store path was exercised with the Gemini profile, but the v0.5 adapters themselves are verified as integrations, not as live accounts. Run a capability test in the app with your own key to verify a real account.
- **Provider database migration (v0.5):** a synthetic schema-v4 database was upgraded to v5 by the release build; `app_settings` survived, the new provider/mode/diagnostic columns were added, and `PRAGMA integrity_check` returned `ok`. The packaged app also started against a fresh v5 database and stayed running.
- **Packaged v0.4 launch:** `bread.exe` (0.4.0) started from the release build with the v0.3 database and migrated it from schema version 3 to 4 (`app_settings`, `ai_assessments`, and the new candidate/job AI columns), preserving all 12 jobs and 82 candidates. The installer `Bread_0.4.0_x64-setup.exe` is produced by `npm run tauri build`.
- **Packaged v0.3 launch:** `bread.exe` started from the release build with the previous v0.2 database, migrated it from schema version 2 to 3 (`clip_exports` table plus `jobs.transcript_json`), and preserved all 10 jobs, 44 candidates, and completed analyses.
- **Non-gameplay negatives:** the Kenta “replay” files are desktop/browser screen recordings, not gameplay, and are excluded from gaming accuracy. They produced 0–3 visual candidates (scores 30–40); the 60 s TikTok feed produced two fused visual+audio candidates (scores 83 and 64). These show the detector’s behavior on menu/scene content, not whether it finds gaming highlights.

Only one real gaming recording was available, so the detection and peak-localization observations above are single-sample findings, not a benchmark. Do not generalize them to a game library.

## Optional AI analysis (multiple providers)

Bread's detector is deterministic signal processing. It can tell that something moved and sounded loud, but not that a goal was scored. The optional AI layer adds semantic understanding from a provider the user chooses, and is **off by default**. Every local feature keeps working with no key, no network, or AI turned off.

**Providers are adapters, not a hard-coded integration.** `worker/bread_worker/providers/` defines one contract (probe text, probe images, probe native video, list models, produce a structured assessment, normalize errors, time out, cancel). `gemini_adapter.py`, `groq.py` and `openai_compat.py` implement it; `providers/__init__.py` is the only place that chooses one. The analysis engine never authenticates against a specific API.

- **Google Gemini** — native video. The default model is `gemini-3.8-flash`; `gemini-3.7-flash`, `gemini-3.5-flash` and `gemini-2.5-flash` are also offered. Bread uploads one short segment per window through the documented Files API, asks `generateContent` with a JSON response schema, and deletes the remote file afterwards.
- **Groq** — `https://api.groq.com/openai/v1` with `Authorization: Bearer <key>`. The catalog offers `openai/gpt-oss-120b` and `openai/gpt-oss-20b` as **text-only reasoning** models, and `qwen/qwen3.8-27b` as Groq's documented text-and-image model (up to three images per request). GPT-OSS is never described as seeing video or images; it reasons over the transcript, detector events and candidate metadata. Qwen receives sampled still frames, not a video file.
- **Custom OpenAI-compatible** — base URL, model ID, Chat Completions by default (the compatible Responses API is an opt-in choice), bearer auth, and optional model discovery through `GET /models`. For local inference servers, `http://localhost` is accepted; everything else must use HTTPS. A custom endpoint is never assumed to support images: declare it, then pass the image test.

**Profiles and keys.** Every profile stores its id, name, type, base URL, protocol, model, declared capabilities, verified capabilities, selected analysis mode, connection status and last test. Keys live in the Windows Credential Manager under `Bread/Provider/<profile id>` (`CredWriteW` in `src-tauri/src/credentials.rs`), read back after saving to verify, and deleted with the profile. They are never stored in SQLite, the frontend, a log, a file or a command line. On upgrade, a 0.4.x key under `Bread/GeminiApiKey` is copied once into the Gemini profile and the legacy target is removed.

**What can be sent, by mode.** Native video sends one short segment per window. Sampled-frame analysis sends a configurable number of still frames (bounded by the provider's documented limit) plus timestamped evidence; it is not continuous video understanding. Text-assisted analysis sends no media at all, only the transcript excerpt, detector events and candidate metadata. The app states which mode is used, and the privacy notice for the active provider is required before any evidence is sent. For Gemini, the consent screen also states that Google says content submitted on its free tier may be used to improve its products; Bread never uploads the full recording, only the selected window or evidence.

**Staged pipeline** (`worker/bread_worker/ai.py` plans and validates, `evidence.py` builds the text package, `frames.py` samples stills, `gemini.py` speaks the Gemini protocol, `providers/*` speak the others, `worker/ai_worker.py` orchestrates):

1. The local detector runs first and produces the ranked candidates, exactly as before.
2. `plan_windows` takes every candidate plus a bounded number of promising low-confidence candidates and periodic sampled windows, so a provider can also surface moments the detector missed. `max_windows` caps cost.
3. The declared input is prepared: a cut MP4 segment, a few JPEG frames, or a text evidence package.
4. The provider is asked with an explicit definition of a worthwhile gameplay highlight (goal, round win, clutch, skilled play, unexpected death, funny glitch, decisive fight — not menus, lobbies, loading screens or ordinary traversal). The prompt never asks for "viral moments".
5. Every provider's reply is normalized to the same schema: `is_highlight`, `event_type`, `interest_score`, `peak_offset_seconds`, `reason`, `visual_focus`, `mostly_menu`. JSON must parse, `is_highlight` must be boolean, the score is clamped to 0–100, a highlight without a usable offset is **rejected rather than given an invented timestamp**, offsets are clamped to the analysed window, and out-of-range focus coordinates are dropped. Responses are validated identically whether they came from Gemini, Groq or a custom endpoint.
6. Evidence is fused, not replaced. An AI highlight scores `0.6 × local + 0.4 × AI`; an AI rejection demotes the local candidate to `0.45 × local`; a locally strong visual-only highlight is never discarded for lacking speech. An AI-detected highlight inside a sampled window becomes a new candidate only with a valid timestamp. Each accepted assessment records provider, model, input mode, window, original offset and the normalized result in `ai_assessments`; rejected windows are stored as diagnostics and never become candidates.
7. Titles come only from model output. The local title stays in its own column.

**No silent fallback.** If the provider fails, the AI stage fails with the actual error. Nothing is marked AI-reviewed, no other provider is tried, and no local-only candidate is presented as an AI highlight. A local candidate the provider never assessed stays visible as local evidence and is labelled `LOCAL ONLY · NOT AI-ASSESSED` in the results list. The user can test or switch providers and retry.

**Capability honesty.** A capability is only used for analysis after its own test passed: text generation, a synthetic image request, or a synthetic video upload where the provider documents video input. Saving a key is reported as *key saved, untested*, never as connected, and a successful text test never marks a model video-ready. Video-ready, image-ready and text-ready are separate states.

**Reliability.** Requests have timeouts, exponential backoff with `Retry-After` support for 429/5xx, a bounded number of retries, explicit handling for invalid keys, unavailable models, exhausted quota, empty replies and malformed JSON, plus cancellation through the stdin channel. A rate limit or failure only ends the AI stage: the local job, its candidates and its clips are untouched. Bread never retries an exhausted quota in a loop, does not claim any provider is free, and does not promise universal compatibility with proprietary APIs.

**Statuses shown in the app:** not configured / key saved · untested / connecting / connected / text ready / image ready / video ready / auth failed / model unavailable / rate limited / network error / provider error, plus the models that took part in each run.

## Optional local speech models

The baseline audio/video path runs without AI packages. Silero VAD activates when the `silero-vad` package is installed. Faster-Whisper activates only when a complete local CTranslate2 model folder is found; Bread uses CPU int8 and `local_files_only=True` and never downloads a model automatically.

On this machine the optional stack lives in the project `.venv` (Python 3.12):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r worker/requirements-optional.txt
```

Download a model separately, for example `Systran/faster-whisper-base.en`, into `.models/faster-whisper-base.en`. Model discovery checks `BREAD_WHISPER_MODEL` first, then `BREAD_MODELS_DIR`, then `.models` folders found by walking up from the working directory and from the worker's packaged location. This means the source checkout and a packaged build both find `D:\Bread\.models`; an installed copy can point `BREAD_MODELS_DIR` at its model folder.

Transcription is optional and is skipped when the selected audio is effectively silent or no model is available. The desktop host allows at least **120 seconds** of worker idle time (7% of recording duration for long files, capped by a 12-hour total runtime), and the worker emits 10-second heartbeats while a model loads or transcribes, so model initialization does not trip the idle timeout.

Bread looks for Python 3.11+ in common Windows install locations and through the `py -3`, `python3`, and `python` commands. For a non-standard installation, set `BREAD_PYTHON` to the Python executable path before starting Bread. FFmpeg and FFprobe must be on `PATH`.

## Optional local AI clip titles

For AI-generated clip titles, run a local Ollama-compatible service and set `BREAD_TITLE_MODEL` to an installed model name before starting Bread. The default endpoint is `http://127.0.0.1:11434/api/generate`; `BREAD_TITLE_ENDPOINT` can point to another localhost endpoint. Bread sends only the clip's short transcript and analysis evidence to that local service. If no model responds, Bread still saves the clip with a descriptive title based on the detected signals and timestamp. This title model is separate from Faster-Whisper transcription.

## Requirements

- Node.js 20.19+ or 22.12+.
- Rust stable and the Tauri Windows prerequisites: WebView2 and the Microsoft C++ build tools (or a compatible GNU toolchain).
- Python 3.11+ for the analysis worker.
- FFmpeg/FFprobe on `PATH`.

## Run on Windows

```powershell
npm ci
npm run tauri dev
```

For a release build and launch, use the Tauri CLI so the production `custom-protocol` feature is enabled:

```powershell
npm run tauri build
.\run-bread.cmd
```

If you invoke Cargo directly, you must enable the feature yourself. Without it Tauri builds a development binary that loads `http://127.0.0.1:1420` instead of the embedded UI:

```powershell
cargo build --release --features custom-protocol --manifest-path src-tauri/Cargo.toml
```

After building, double-click `run-bread.cmd` to launch the desktop app with its database, WebView profile, temporary files, and model cache contained under `.runtime` in this project. Desktop apps started by command sessions may be closed when the session ends; launching this script from Explorer runs it outside that session.

## Verify

```powershell
npm run build
cargo check --manifest-path src-tauri/Cargo.toml
npm run test:worker
cargo test --manifest-path src-tauri/logic-tests/Cargo.toml
```

`npm run test:worker` runs 117 Python tests. Besides detection, they render real files through the short-form pipeline and assert on FFprobe output and decoded pixels: canvas dimensions per preset, `yuv420p`, audio presence/absence, Full-frame edge preservation, crop position at both extremes, burned-in captions, cancellation cleanup, and the export worker's JSONL protocol. Eighty further tests cover the cloud layer against mock transports (47 in `test_ai.py` and 33 in `test_providers.py`) — valid and invalid JSON, missing and out-of-range timestamps, clamped scores, dropped focus coordinates, window planning (including that the host's camelCase candidate fields keep their real timestamps), 429/backoff, quota exhaustion, invalid keys, upload failures, cancellation, missing keys, remote/temporary cleanup after both success and failure, and one that launches the worker script itself so the entry point and stdin key handshake stay working. The Rust logic tests compile the same `src-tauri/src/logic.rs` used by the desktop crate and cover extension filtering, frame-rate formatting, job IDs, worker idle-timeout policy, and short-form setting validation (including that the Original preset forces source framing).

On this Windows GNU toolchain, a Tauri-linked Rust test binary fails at process startup with `STATUS_ENTRYPOINT_NOT_FOUND` (`0xc0000139`), while the desktop binary builds and runs normally. The `logic-tests` crate is the verified alternative: `cargo test --manifest-path src-tauri/logic-tests/Cargo.toml` passes 7/7 without linking Tauri. Do not report the Tauri test harness as passing on this machine.

## Current limits

- Only one real gaming recording was available; the detection and peak-localization findings are single-sample observations, not a calibrated benchmark.
- The 15-second pre-roll is deliberate context, not a detection boundary. A short goal can therefore have a much earlier start than the action; the peak is intended as the primary timestamp, but on `1026.mp4` it selects a later tab-out. See [worker/EVALUATION.md](worker/EVALUATION.md).
- The detector is generic, not game-specific. Menus, alt-tabs, and large scene changes can score; quiet gameplay can still be missed if motion and histogram change stay below the gates.
- Multi-track coalescing and adaptive audio baselines are covered by synthetic/unit tests, but no real multi-track gameplay recording was available for measurement.
- Speech is used as positive evidence. VAD does not suppress every audio anomaly caused by commentary, so speech-heavy streams can still surface loud-talk candidates; this was not tuned on a labeled speech-heavy gameplay set.
- VAD and transcription depend on the optional local packages/models. The app remains useful without them.
- One analysis runs at a time. The worker decodes the source separately for audio and video.
- Captions exist only as burned-in text generated from saved transcription. There is no editable subtitle track, cloud source, account integration, or platform stream downloading. Clip title quality depends on the separate optional local-token model; evidence titles are used when it is unavailable.
- Short-form framing is deterministic cropping and letterboxing. Gemini can suggest a focus point per candidate, but Bread does not track a subject across frames and never changes framing on its own.
- Exports always use CPU libx264; GPU encoders are not offered, so long batches are slower on weak hardware than an NVENC build would be.
- One short-form export batch runs at a time, and only one analysis runs at a time.
- The Rust Tauri-linked unit-test harness remains blocked by the toolchain issue described above; the desktop build and the Tauri-free logic tests are verified.
