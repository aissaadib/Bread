# Findings — Bread as found before the YouTube work

## Repository state (verified)

- Branch `feature/reels-format-verification`, HEAD `d88b4b4`.
- 70 paths differ from HEAD: the ClipsAI switch, URL import, Postiz, auto-clips
  pipeline. Nothing committed; must stay that way.
- Untracked additions include `src-tauri/src/auto_clips.rs`,
  `migrations/007`, `migrations/008`, `worker/bread_worker/clipsai*`.

## Verified working paths

- `download.rs` + `worker/download_worker.py`: yt-dlp probe/download into the
  app data staging folder, FFprobe validation, `source_downloads` provenance.
- `lib.rs::start_analysis_tracked` + `clipper_worker.py`: Faster-Whisper word
  timestamps, ClipsAI `ClipFinder`, candidates persisted in `candidates`.
- `exports.rs` + `export_worker.py`: FFmpeg renders per clip, atomic
  `.partial.mp4` → `clip_NNN.mp4`, FFprobe verification, cancel/retry.
- `auto_clips.rs`: URL → download → analysis → batch render → per-title folder
  under `Downloads/Bread Shorts/<title>/`.
- `storage.rs`: SQLite at `BREAD_DATA_DIR/bread.sqlite3`, schema v8, additive
  migration chain, restart recovery, WAL.
- `credentials.rs`: raw `CredWriteW`/`CredReadW`/`CredDeleteW` FFI, already used
  for Postiz keys (`Bread/Postiz`). Reusable verbatim for YouTube tokens.
- `postiz.rs`: the established pattern for an opt-in integration — credential in
  Credential Manager, base URL in `app_settings`, state snapshot command.
- `app_settings(key,value)` table from migration 004 is the settings store.

## Reusable for YouTube

| Need | Existing asset |
| --- | --- |
| Token storage | `credentials.rs` platform module |
| Clip discovery for the queue | `clip_exports` rows with `status='completed'` and `output_path` |
| Source title / transcript / excerpt | `sources`, `jobs.transcript_json`, `candidates.segment_text` |
| Long-running work + cancellation | `exports.rs`/`auto_clips.rs` patterns, `AppState` mutexes |
| Settings | `setting`/`set_setting` |
| Error surfacing in UI | `error-message`, `success-note`, `inline-note` classes |

## Gaps this work must fill

- No HTTP client in Bread's own dependency set (Postiz shells out to Python).
  YouTube OAuth and upload must be native Rust so tokens never reach the worker.
- No OAuth, no Google client configuration, no upload, no processing polling.
- No metadata generator: `candidate.title` is a short ClipsAI-derived label, not
  a YouTube title/description/tag set.
- No deletion of local media anywhere in the app (Postiz never deletes).

## Constraints discovered in code

- `credentials.rs::validate_key` rejects whitespace and requires >= 8 chars —
  OAuth refresh tokens and client secrets fit, but the validator is API-key
  specific; YouTube needs its own length-only validator.
- `clip_exports.output_path` is the authoritative local path of a rendered clip.
- Sources imported by URL live under app data `media/`; clips live under
  `Downloads/Bread Shorts/<title>/`.
