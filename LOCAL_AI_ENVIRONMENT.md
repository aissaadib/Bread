# Local AI environment and highlight detection

Environment prepared on **2026-11-22** and the **local highlight-detection feature
implemented and measured on the same machine**. A vision model served by the machine's
existing Ollama install judges timestamped frames cut from the original recording;
Bread still owns evidence extraction, validation, persistence, review and rendering.

Everything below was executed here. Where a value was measured, the command that
produced it follows. Anything not verified is listed as such in §10.

---

## 1. Machine profile

| Item | Value |
| --- | --- |
| OS | Windows 11 Home, 10.0.26300, build 26300 (x64) |
| CPU | 12th Gen Intel Core i7-12700H — 14 cores / 20 threads |
| RAM | 15.7 GB total |
| GPU 1 | NVIDIA GeForce RTX 3050 Ti Laptop — **4096 MiB VRAM**, driver 610.60 |
| GPU 2 | Intel Iris Xe Graphics (integrated) |
| Disk | `D:` 254 GB total, 139 GB free after setup · `C:` 24 GB free |

The 4 GB VRAM ceiling is the binding constraint. The desktop already holds ~1.3 GB
of it before any model loads.

```powershell
Get-CimInstance Win32_OperatingSystem | Select Caption,Version,BuildNumber
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
```

---

## 2. Toolchain

| Tool | Version | Location |
| --- | --- | --- |
| Python (project venv) | **3.12.16** | `D:\Bread\.venv\Scripts\python.exe` |
| Python (system) | 3.14.0 | on `PATH` as `python` / `py` |
| pip (in venv) | 26.3 | added with `ensurepip` during setup |
| Node.js / npm | 22.21.0 / 10.9.4 | `C:\Program Files\nodejs` |
| Rust / Cargo | 1.99.1 | `C:\Users\aissa\.cargo\bin` |
| FFmpeg / FFprobe | **n9.0.2-17** (GPL) | WinGet `BtbN.FFmpeg.GPL.9.0` package |
| Ollama | **0.40.17** | `D:\Apps\Ollama\ollama.exe` |
| Git | 2.56.0 | on `PATH` |

FFmpeg includes `libx264` and `aac`, which Bread's exporter needs.

---

## 3. Python environment

The project venv existed but had **no pip**; it was repaired in place, without
recreating it and without touching the base interpreter:

```powershell
D:\Bread\.venv\Scripts\python.exe -m ensurepip --upgrade   # pip 26.3
D:\Bread\.venv\Scripts\python.exe -m pip install -r worker\requirements-optional.txt
```

| Package | Version | Needed for |
| --- | --- | --- |
| `silero-vad` | 6.2.3 | speech activity detection |
| `faster-whisper` | 1.2.1 | local transcription |
| `av` | 16.1.0 | pinned; 19.x breaks Faster-Whisper metadata here |
| `ctranslate2` | 4.9.0 | Faster-Whisper runtime |
| `torch` | 2.15.0 | Silero VAD |
| `onnxruntime` | 1.32.0 | Silero VAD |
| `numpy` | 2.5.5 | worker acceleration |

Speech model present and untouched: `.models/faster-whisper-base.en` (141 MB).

---

## 4. Ollama service and models

Ollama was already installed and running; it was **reused, not reinstalled**. Its model
store is redirected to `D:\OllamaModels` by a user environment variable that was already
set.

| Setting | Value |
| --- | --- |
| Native API | `http://127.0.0.1:11434` |
| OpenAI-compatible base | `http://127.0.0.1:11434/v1` |
| `OLLAMA_MODELS` (User scope) | `D:\OllamaModels` |
| Processes | `ollama app.exe`, `ollama.exe` (supervisor), `llama-server.exe` (model) |

### Verified installed models

`curl.exe http://127.0.0.1:11434/api/tags` — **actual server output, re-checked for this
task**, not taken from an earlier report:

| Model | Size | Reported capabilities | Quantization | Vision tower |
| --- | --- | --- | --- | --- |
| `qwen2.5vl:3b` | 3.22 GB | `completion`, **`vision`** | Q4_K_M, 3.8B | **yes** (`qwen25vl.vision.*` in `/api/show`) |
| `deepseek-coder:6.7b` | 3.83 GB | `completion` only | Q4_0, 7B | no |

`/api/show` for `qwen2.5vl:3b` reports family `qwen25vl`, 36 text blocks, 32 vision
blocks and a model context length of 128000.

### Capability verification (text and image)

Three independent checks were run, and the results are what the code now relies on:

1. **Text inference** — `/api/chat` with a text prompt returns a completion.
2. **Genuine image understanding** — a real 540×304 gameplay frame captured during the
   earlier Reels verification (`.runtime/reels-verify/frames/source-09s.png`, re-encoded
   to 640 px JPEG exactly as `frames.py` prepares frames) was sent. The model answered:
   *"The image is a screenshot from a racing game where a car is being hit by a large,
   spherical object…"* — the actual scene, not an echo of the prompt.
3. **Server-declared capability** — `/api/tags` and `/api/show` both report the vision
   tower, and `OllamaAdapter.probe_image` refuses to send any image unless they do.

`deepseek-coder:6.7b` is a text model. It is **never** labelled vision-capable: the
adapter raises `ModelUnavailableError` ("text-only model: Ollama reports no vision
tower") before any request, and `worker/tests/test_local_ai.py` asserts that no
`/api/chat` call happens in that case.

### Why the native API is used for inference

Ollama's OpenAI-compatible `/v1/chat/completions` fixes the context at 4096 tokens and
**ignores `options.num_ctx`**. A 4-frame request measured 4174 tokens and failed with
`request exceeds the available context size`. Inference therefore goes through native
`/api/chat` with `"format": "json"`, `num_ctx: 6144` and images in the native `images`
array. 6144 tokens fits four 640 px frames plus the prompt while staying inside a 4 GB
GPU's budget. Model discovery and `/api/show` metadata use the same native API.

---

## 5. Keyless local provider configuration

Bread's provider layer used to require a non-empty API key for every provider. That is
now split by endpoint, in one place:

* `ProviderProfile.is_local` — true for `http://localhost`, `http://127.0.0.1` and
  `http://[::1]` (loopback only).
* `ProviderProfile.requires_key` — the inverse. `ProviderAdapter.__init__` raises
  `MissingKeyError` **only** when a key is required, so a local profile is valid with an
  empty key and no placeholder credential exists anywhere.
* `OpenAICompatAdapter._request` omits the `Authorization` header entirely when the key
  is empty; a cloud request still sends `Bearer <key>`.
* Rust `profile_needs_key()` mirrors the same rule for `ready_reason`, provider status,
  analysis start, probes and model discovery. Loopback providers also skip the
  cloud-consent step, because nothing leaves the machine.

Configure it in **Bread → AI → Providers → Add provider → Ollama (local)**:

| Field | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:11434/v1` |
| Model ID | `qwen2.5vl:3b` (press **Find available models** to list `/api/tags`) |
| Protocol | Chat Completions |
| Capabilities | Text reasoning + Sampled images (declared; the tests verify) |
| Images per request | 3–4 |
| API key | **not required** — the panel shows `NOT REQUIRED` |

Then press **Test text** and **Test images**. Only a passed image test marks the model
image-ready; `resolved_mode` in Rust refuses to run sampled-frame analysis otherwise, and
never silently substitutes another mode or provider.

The active provider, its model and the resolved analysis mode are shown in the
"Active provider" panel and above the **Review with …** button.

### Failures are distinct and never fall back

| Situation | What Bread reports |
| --- | --- |
| Ollama not running | `local_service_unavailable` — "Ollama is not answering at http://127.0.0.1:11434. Start Ollama and test the connection again." |
| Model not pulled | `model_unavailable` — names the missing model |
| Text-only model asked for images | `model_unavailable` — "text-only model… will not send frames to it" |
| Slow model | request timeout (120 s default per request) |
| Malformed reply | `invalid_json` / `invalid_timestamps` / `clip_too_long` … after a bounded retry |

No cloud provider is ever selected automatically, and existing non-AI analysis is
untouched when local AI fails.

---

## 6. How local highlight detection works

Bread's existing worker architecture is reused end to end; nothing is a parallel
pipeline.

```
Rust host (src-tauri/src/ai.rs)
  └─ ai_worker.py --request <file>          (worker, key over stdin — empty for local)
       ├─ bread_worker.ai.plan_windows      candidate windows, strongest local score first
       ├─ bread_worker.frames.extract_frames timestamped JPEGs from the original file
       ├─ OllamaAdapter.assess_frames       native /api/chat, format=json, num_ctx=6144
       ├─ bread_worker.ai.parse_assessment  strict validation + absolute timestamps
       └─ ai_item JSONL events
  └─ storage.apply_ai_item                  candidates table, AI columns only
  └─ existing review UI / FFmpeg export
```

### Evidence

* Windows come from Bread's own candidates (local visual/audio detector) plus periodic
  samples, with pre-roll and post-roll context: default 22 s window, 4 s before and 6 s
  after the peak, 2 sample windows.
* Every frame is cut from the **original recording** and carries its absolute timestamp.
  Frame times cluster around the candidate peak (one frame on the peak, neighbours at
  quarter-window steps) instead of being evenly spread, so the moment that matters is
  sampled more densely than its context.
* A candidate window whose local score is ≥ 60 gets one extra frame (still bounded by
  the provider's `maxImages`).
* Transcript lines overlapping the window are passed with both window-relative and
  absolute seconds; a window with no speech says so. Audio is not required: a silent
  recording still produces a valid assessment.
* The prompt states the frames are stills, lists each frame's offset **and** its absolute
  recording time, and forbids speculation beyond them.

### Structured output

The model must return one JSON object with `is_highlight`, `event_type`/`category`,
`interest_score`, `confidence`, `peak_offset_seconds`, `start_offset_seconds`,
`end_offset_seconds`, `mostly_menu`, `reason` and optional `visual_focus`. A literal
example is in every prompt: small local models follow an example far more reliably than
a prose schema.

### Validation (Bread, never the model)

`ai.parse_assessment` enforces, in order:

| Check | Failure |
| --- | --- |
| JSON (fenced JSON accepted), object shape | `invalid_json` / `invalid_shape` |
| `is_highlight` boolean | `missing_is_highlight` |
| Numeric `interest_score` (or `confidence` 0–1 / 0–100) | `missing_interest_score` |
| Peak present when a highlight is claimed | `missing_peak` |
| Offsets within the window (1–3 s proportional tolerance; further is rejected) | `peak_out_of_bounds`, `start_out_of_bounds`, `end_out_of_bounds` |
| Window inside the recording duration | `window_out_of_bounds` |
| `start ≤ peak ≤ end` | `invalid_timestamps` |
| Positive duration | `zero_duration` |
| Duration ≤ configured maximum | `clip_too_long` |
| Clip inside the recording | `clip_out_of_bounds` |
| Confidence clamped to 0–100 | (clamped, not rejected) |
| Unknown category | falls back to `other` |

Absolute timestamps are computed here as `window.start + offset`, so the same reply in
two windows maps to two different times — the unit tests assert exactly that. A reply
that fails validation is retried once with the rejection reason appended to the prompt;
if it fails again the window is rejected and recorded, and **no candidate is created**.

Duplicates are deterministically merged: `ai.merge_candidates` keeps the highest
`combinedScore` per overlap group (≥ 60 % of the shorter clip), and
`storage.apply_ai_item` updates a substantially overlapping stored candidate instead of
inserting a second one, so a retried job is idempotent.

### Persistence and provenance

* `candidates` rows keep the local detector's columns untouched and write AI evidence to
  `ai_title`, `ai_event_type`, `ai_reason`, `ai_score`, `ai_peak_ms`, `ai_focus_x/y`,
  `combined_score`, `ai_provider`, `ai_model`, `ai_is_highlight`.
* AI-created rows use `origin = 'ai'` and `title_source = 'ai_local'` (or `'ai_cloud'`),
  which is how the review UI and history distinguish them from detector candidates.
* Every validated assessment is also written to `ai_assessments`, including rejections,
  with the provider, model and input mode.
* Review, accept/reject and export are the existing code paths: accepted candidates go
  through Bread's own FFmpeg exporter with the user's current output settings. No second
  export implementation exists.

### Preferences

Stored in `app_settings` and applied to the prompt **and** the validation bounds:

| Setting | Effect |
| --- | --- |
| Maximum clips | Caps new AI candidates; windows are reviewed strongest-first, so the cap is deterministic. Later highlights are still assessed and recorded, but cannot create a candidate. |
| Clip length | `max_clip_seconds`; a longer model clip is rejected, not trimmed. |
| Detection sensitivity | Strict / balanced / eager wording in the prompt. |
| Game or genre | Context sentence. |
| Event types | Click a type to cycle allow (`+`) → block (`−`) → open (`·`). A blocked type is recorded as evidence but can never promote a candidate. |
| Custom instructions | Free text, appended verbatim. |

The model may return zero highlights; that is a valid, non-error outcome.

---

## 7. Measured real-gameplay evaluation

**Recording:** `C:\Users\aissa\Downloads\1026.mp4` — 1920×1080, 30 fps, **36.73 s**,
with audio. Rocket League gameplay, ending with a ~2 s tab-out to a web browser.

**Ground truth** (`.runtime/local-ai-eval/ground-truth.json`) was established by viewing
a 1 fps contact sheet plus 0.5 s frames around each suspect moment. The scoreboard text
was not legible at this resolution, so the labels identify the two visually unambiguous
goal-explosion events, not the scoring team.

| Label | Start | Peak | End | Category |
| --- | --- | --- | --- | --- |
| H1 | 18.5 s | **20.0 s** | 21.5 s | goal (hex goal-explosion effect) |
| H2 | 32.5 s | **33.6 s** | 34.5 s | goal (explosion at full time) |
| Boring | 7.0–17.5 s and 22.5–31.0 s | | | ordinary midfield play |
| Non-gameplay | 34.6–36.7 s | | | tab-out |

**Matching rule, defined before scoring:** one-to-one, highest `combinedScore` first; a
detection matches a label when its peak falls inside the label window expanded by
**± 3 s**.

**Configuration:** `max_windows 6`, `frames_per_window 4`, `window_seconds 12`,
`max_clips 4`, `max_clip_seconds 20`, sensitivity balanced, genre "Rocket League",
2 activity candidates → 3 windows, sampling every 10 s (denser than the shipping
300 s default so a 37 s clip gets real coverage).

**Results**

| Metric | Value |
| --- | --- |
| Labelled highlights | 2 |
| Detections | 2 |
| True positives | **1** (peak 20 000 ms vs label 20 000 ms → **0 ms error**) |
| False positives | **1** (peak 11 766 ms, inside the boring 7.0–17.5 s region) |
| Missed highlights | **1** (H2) |
| Precision / recall | **0.50 / 0.50** |
| Mean / max timestamp error (matched) | **0 ms / 0 ms** |
| Boring sections selected | 1 |
| Windows rejected by validation | 1 |

The rejected window was the 29.6–36.7 s one that contains H2: the model twice returned
`peak_offset_seconds 10.0` for a 7.07 s window, which Bread refused
(`peak_out_of_bounds`). The failure is reported, not smoothed over.

**Resource usage (same run)**

| Metric | Value |
| --- | --- |
| Wall time, 3 windows | 46.6 s |
| Inference time | 25.8 s total (incl. one retry) — 12.9 s per window |
| Peak model-server RAM (`llama-server`) | **2711 MB** |
| Peak GPU memory, whole device (`nvidia-smi`) | **3554 MiB** of 4096 |
| Peak client-process RAM | 35 MB |
| Client-process CPU | 1.1 s (0.02 average cores — the model does the work in its own process) |
| Inference failures | 1 (`peak_out_of_bounds`, after retry) |

GPU memory is the whole-device figure, so it includes the desktop; no per-process GPU
figure is exposed by this driver. The first request of a session also includes model
load, so cold latency is higher than the ~5–6 s warm per-window figure in §7's first run.

**Interpretation.** One 37 s recording with two labels is a smoke measurement, not a
benchmark: 0.50 precision on two detections has a very wide confidence interval. What it
does establish is that the pipeline finds a real goal **at the exact labelled timestamp**
from raw frames, and that when the model produces an impossible timestamp Bread rejects
it instead of inventing a clip. Detection quality with this 3B model is visibly weaker
than a cloud model: it also called ordinary midfield play a goal.

---

## 8. Tests and checks

All run on this tree after the implementation.

| Check | Command | Result |
| --- | --- | --- |
| Python workers | `.venv\Scripts\python.exe -m unittest discover -s worker\tests` | **160 tests, OK** (28.2 s) |
| Local AI suite | `.venv\Scripts\python.exe -m unittest worker.tests.test_local_ai` | **41 tests, OK** |
| Rust host | `cargo check --manifest-path src-tauri/Cargo.toml` | pass (exit 0) |
| Rust logic | `cargo test --manifest-path src-tauri/logic-tests/Cargo.toml` | **8 passed**, 0 failed |
| Frontend build | `npm run build` | pass (exit 0) |
| Real recording | `.venv\Scripts\python.exe worker\evaluate_local_highlights.py --source … --labels …` | see §7 |
| Environment smoke | `.venv\Scripts\python.exe worker\verify_local_ai.py` | 11/11 PASS |

`worker/tests/test_local_ai.py` covers: loopback detection, keyless local adapter vs
cloud `MissingKeyError`, absence/presence of the `Authorization` header, capability
detection from `/api/tags` and `/api/show`, refusal to send frames to a text model, the
vision probe, stopped-server and unknown-model errors, native `/api/chat` payload
(`format`, `num_ctx`, `images` array), absolute conversion from window offsets in two
different windows, clip ordering/bounds/duration/confidence validation, overlap merging
(deterministic and stable), preference clamping and prompt content, the clip cap,
cancellation, invalid-JSON retry-then-reject, absence of any cloud fallback, and a
keyless end-to-end run.

`src-tauri/logic-tests/lib.rs` adds a storage test proving that a model-proposed clip
keeps its validated start/end, records `ai_local` provenance, is idempotent on retry, and
cannot be promoted past the clip cap.

The real-recording harness (`worker/evaluate_local_highlights.py`) calls the same
`plan_windows`, `extract_frames`, `build_frame_prompt`, `parse_assessment`,
`normalized_result` and `merge_candidates` code the app calls, and writes every
assessment, rejection, metric and resource figure to JSON.

---

## 9. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| "Ollama is not answering at http://127.0.0.1:11434" | The server is stopped. Start Ollama; `curl -m 3 http://127.0.0.1:11434/api/version` should answer. The `ollama` CLI hangs when no server is listening, so probe with curl. |
| "text-only model… will not send frames" | The selected model has no vision tower. Use `qwen2.5vl:3b` or switch the profile to text-assisted analysis. |
| "no installed model named …" | `ollama pull <model>` and press **Find available models** again. |
| Request exceeds context | Fixed in code: inference uses native `/api/chat` with `num_ctx 6144`. If you raise frames per window above 4, expect slower inference and more VRAM. |
| Image test passes but analysis is poor | 3B-model quality. Lower frames per window, raise sensitivity to strict, or add a genre/instruction. |
| Very slow first response | Cold model load. Subsequent windows reuse the loaded model. |
| `BREAD_PYTHON` unset for an installed build | The installed 0.4.0 build does not discover the project venv. Launch via `run-bread.cmd`, or set `BREAD_PYTHON=D:\Bread\.venv\Scripts\python.exe`. |

---

## 10. Known limitations

Recorded rather than papered over.

1. **Detection accuracy rests on one 37 s recording with two labels.** Precision and
   recall of 0.50 are a smoke measurement, not a benchmark. A labelled set of 10–20 real
   recordings is still needed.
2. **Small-model quality.** `qwen2.5vl:3b` named a goal at the exact labelled timestamp
   but also flagged ordinary play, and twice produced an impossible peak offset for a
   short window. Expect weaker judgement than a cloud model.
3. **Sampled frames are not video understanding.** Four stills per window cannot show
   continuous motion; the prompt says so and `INPUT_MODE_NOTES` repeats it. Ollama has no
   documented native video input over these APIs.
4. **Partial GPU offload.** With the desktop holding ~1.3 GB, roughly half the weights
   sit on the GPU and the rest in system RAM (peak `llama-server` RSS 2711 MB). Heavy GPU
   use will slow inference.
5. **No full-app GUI click-through was performed.** The provider path, the worker, the
   validation and the persistence layer were verified through Bread's own classes and a
   real recording, and the four project checks pass — but nobody pressed **Test images**
   → **Review with Ollama** in the running desktop window this session, so the in-app
   result remains unverified.
6. **Audio is not sent to the model.** The sampled-frame path provides transcript cues
   and detector signals as text; it does not upload audio. The evaluation recording's
   audio was not used, so audio-assisted detection is untested here.
7. **No per-process GPU memory.** `nvidia-smi` reports the whole device, which includes
   the desktop.
8. **Absent cloud consent flow.** Local providers deliberately skip the cloud consent
   step; if a future policy wants consent for on-device models too, that is a product
   decision, not a bug.
9. **Tauri-linked Rust test harness still fails on this GNU toolchain**
   (`STATUS_ENTRYPOINT_NOT_FOUND`); the `logic-tests` crate is the verified alternative.

---

## 11. Summary of changes made in this task

| Area | Change |
| --- | --- |
| Providers | `providers/ollama.py` (new): keyless local adapter, `/api/tags` + `/api/show` capability detection, native `/api/chat` with JSON mode and `num_ctx`, distinct local failure codes |
| Providers | `base.py`: `is_local_endpoint`, `Profile.is_local` / `requires_key`, `LocalServiceUnavailableError`, key required only for non-loopback endpoints |
| Providers | `openai_compat.py`: no `Authorization` header for a keyless endpoint |
| Providers | `__init__.py`: `ollama` kind in the catalog and registry |
| Analysis | `ai.py`: clip start/peak/end in the schema, preferences block, strict validation, confidence aliases, `is_local`-aware output, overlap helpers and deterministic merge |
| Analysis | `frames.py`: peak-dense frame sampling, absolute timestamps |
| Analysis | `evidence.py`, `ai.py` prompts: literal JSON template, preferences, absolute frame times |
| Worker | `ai_worker.py`: keyless runs, clip bounds, `clipAllowed` cap, adaptive frame count, bounded corrective retry, exclusion filters |
| Rust | `ai.rs`: `ollama` kind, keyless gating, local privacy text, preference settings and event vocabulary |
| Rust | `storage.rs`: validated clip bounds, `ai_local` provenance, overlap de-duplication, retry idempotence |
| UI | `AiProviders.tsx`: local provider support without a key, preference controls, active provider/model display |
| Tests | `worker/tests/test_local_ai.py` (41), one new Rust storage test |
| Tooling | `worker/evaluate_local_highlights.py` (real-recording evaluation with metrics and resource sampling) |
| Docs | this file |

Not changed: existing Gemini/Groq configurations, the local detector, the export
pipeline, the database schema (no migration was needed), and any global environment
variable. No commit was made.
