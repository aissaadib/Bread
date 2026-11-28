# Bread — stream clip finder

Bread takes a local recording, transcribes the speech on the device, finds the
topic segments worth publishing, and shapes any candidate into a true 9:16 MP4.
It accepts MP4, MKV and WebM files; it does not download platform streams except
through the explicit URL-import tab.

Clip detection is **ClipsAI** — the real upstream library (MIT), vendored into
`worker/bread_worker/clipsai/`. Bread no longer ships an audio-peak detector, a
visual frame-difference detector, a lexical TextTiling imitation, a signal-fusion
ranking stage or an AI review provider. See [docs/CLIPSAI.md](docs/CLIPSAI.md)
for the integration, licensing audit and measurements.

## How a recording is analyzed

1. **Probe** — FFprobe validates the file and records duration/streams.
2. **Extract audio** — FFmpeg decodes a temporary 16 kHz mono WAV, removed after use.
3. **Transcribe** — Faster-Whisper (WhisperX's ASR engine) runs locally with
   word timestamps and Voice Activity Detection. Transcripts are cached per
   source + model + decoding settings.
4. **Segment** — NLTK's punkt splits the transcript into sentences and ClipsAI's
   `Transcription` derives character, word and sentence timings.
5. **Find topics** — ClipsAI's `ClipFinder` embeds each sentence
   (`all-MiniLM-L6-v2`) and runs its multi-round TextTiling segmentation.
6. **Select** — ClipsAI clips become candidates with word-aligned boundaries,
   a minimum/maximum duration, a speech-coverage score, sentence evidence and a
   transcript excerpt. Nested/overlapping clips are reduced to the strongest
   non-overlapping set (max 12).
7. **Deliver** — candidates are stored in SQLite, shown in the results list,
   opened in the short-form studio, and exported through the existing FFmpeg
   pipeline. Preview MP4s are written to `Downloads/<recording name>/`.

A candidate's score reflects **speech coverage inside the segment**, not a
probability that the moment is interesting. ClipsAI finds spoken topics; it does
not know what happened on screen.

## What it will not do

- No speech → no candidates. Silent gameplay, music-only footage and voice-free
  recordings are reported as "no speech" rather than filled with visual guesses.
- No cloud calls. Transcription, embeddings and segmentation are local.
- No model downloads at analysis time. Missing models fail with a clear message.

## Models and dependencies

| Model | Location | Size |
| --- | --- | --- |
| `faster-whisper-base.en` | `.models/faster-whisper-base.en/` | 141 MB |
| `all-MiniLM-L6-v2` | `.models/text-embedding/all-MiniLM-L6-v2/` | 88 MB |
| NLTK `punkt` (English) | `worker/nltk_data/` | 0.7 MB |

Both models and the tokenizer data are bundled by the installer. Overrides:
`BREAD_WHISPER_MODEL`, `BREAD_MODELS_DIR`, `BREAD_EMBEDDING_MODEL`,
`BREAD_NLTK_DATA`, `BREAD_TRANSCRIPT_CACHE`, `BREAD_FORCE_CPU`.
Python dependencies are pinned in `worker/requirements-optional.txt`.

**GPU status:** the analysis code selects CUDA when it is usable. On the target
laptop the installed PyTorch is CPU-only and ctranslate2's CUDA runtime is
missing `cublas64_12.dll`, so transcription reports a CPU fallback (int8). With a
CUDA 12 PyTorch and cuDNN 9 installed, `transcription.device: "cuda"` runs on the
GPU. CPU measurement: 33 s of speech transcribed in 2.37 s (13.9× realtime),
526 MB peak RSS.

## Short-form studio

- Vertical 9:16, square, or original framing; fill-screen crop or full-frame.
- Editable clip start/end, playhead, preview and playback.
- Optional burned-in captions, generated only from real word timestamps.
- Batch export with per-item progress, cancellation, retry, and "open/reveal".
- Quality (CRF 14–28), disk-space check, `.partial.mp4` cleanup on failure.

## Publishing and URL import

- **URL import:** yt-dlp probe + download, provenance kept in `source_downloads`;
  the downloaded file becomes an ordinary `sources` row.
- **Postiz:** channels, upload, draft/schedule publish, status refresh, delete and
  disconnect. The API key is stored in Windows Credential Manager, never SQLite.

## YouTube channel publishing

Bread can upload its own rendered clips to the user's channel through the
official YouTube Data API v3. No scraping, no Studio automation, no Google
password, no Postiz detour.

### One-time Google Cloud setup

1. Create a project at <https://console.cloud.google.com>.
2. **APIs & Services → Library → YouTube Data API v3 → Enable.**
3. **OAuth consent screen:** choose *External* (or *Internal* for a Workspace
   org), add the publishing account as a test user while the app is unverified,
   and add the scopes `youtube.upload` and `youtube.readonly`.
4. **Credentials → Create credentials → OAuth client ID → Desktop app.**
   Desktop clients accept the loopback redirect
   `http://127.0.0.1:<random port>` that Bread opens, so no redirect URI has to
   be registered.
5. Open Bread → **Publish to YouTube → Open**, paste the client ID and client
   secret, then **Connect YouTube**. The consent screen opens in the system
   browser; the channel is read back with `channels.list?mine=true`.

Developers can skip step 5 by exporting `BREAD_GOOGLE_CLIENT_ID` and
`BREAD_GOOGLE_CLIENT_SECRET` before launching Bread.

### What is stored where

| Item | Location |
| --- | --- |
| Google client secret | Windows Credential Manager, `Bread/YouTube/ClientSecret` |
| OAuth refresh token | Windows Credential Manager, `Bread/YouTube/RefreshToken` |
| Channel identity, upload ledger, metadata | SQLite `youtube_account`, `youtube_uploads` |
| Access token | process memory only, refreshed on demand |

Disconnecting revokes the token at Google, deletes the credential and forgets
the channel row; uploaded videos and their history are untouched.

### Publishing behaviour

- The queue lists every rendered clip (automatic and manual exports).
- Titles, descriptions and tags are generated locally from the clip's own
  segment text, the source title and the uploader. No cloud AI is called.
- Every upload is published **public**. Bread has no unlisted or private mode;
  the privacy shown in the review fields is always Public.
- Uploads use the resumable `videos.insert` protocol in 8 MiB chunks, so an
  interrupted transfer resumes from the last acknowledged byte after a retry or
  a restart.
- "Uploaded" and "processed" are separate states. Bread polls
  `videos.list?part=status,processingDetails` until YouTube reports
  `succeeded`.

### Local cleanup (off by default)

Two independent switches, both off until enabled:

1. **Delete local clips after successful YouTube processing** — the MP4 is
   removed only after a succeeded upload, a verified video id and URL, a
   confirmed processing success, and only when the path is inside Bread's own
   folders (`Downloads/Bread Shorts`, the app data folder) and matches the
   export record. The clip, its timestamps, transcript and YouTube link stay in
   history.
2. **Delete downloaded source after all its clips are uploaded** — only for
   recordings Bread downloaded itself, only when every rendered clip from it has
   a processed YouTube video, and never while an analysis or *Get clips* job is
   running.

## Data

A versioned SQLite database under the app data directory stores sources, jobs,
candidates, exports, publications and settings. Migration 7 adds ClipsAI
provenance (`analysis_engine`, `analysis_model`, `segmentation_json`,
`analysis_meta_json`) and candidate metadata (`segment_text`, `sentence_count`,
`speech_coverage`). Existing jobs are marked `bread-legacy`; their clips, exports
and sources are preserved and never reinterpreted as ClipsAI results.

## Development

```bash
npm install
python -m venv .venv && .venv/Scripts/pip install -r worker/requirements-optional.txt
npm run dev                 # Vite
npm run tauri dev           # desktop shell
npm run build               # typecheck + frontend bundle
npm run test:worker         # Python suite (real FFmpeg/Whisper/ClipsAI tests)
npm run tauri build         # NSIS installer
```

`BREAD_PYTHON` selects the interpreter used for worker processes; the source
checkout falls back to `.venv/Scripts/python.exe`.

## Tests

`npm run test:worker` currently runs 103 tests. They include real media
fixtures: Windows SAPI speech rendered to WAV/MP4, real Faster-Whisper output
with word timestamps, real ClipsAI TextTiling over sentence embeddings, noisy and
long recordings, cancellation, missing/broken model errors, the worker's JSONL
protocol, export rendering verified with FFprobe, and regression tests proving
the removed analyzers and AI review cannot run again.
