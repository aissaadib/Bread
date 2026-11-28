# Task plan — YouTube channel integration, AI metadata, automatic publishing

## Goal

Extend Bread (local-first Tauri app) so a user can connect their own YouTube
channel through Google OAuth, generate fitting metadata for clips Bread already
produces, upload selected clips with a resumable `videos.insert`, track YouTube
processing, and optionally delete local files only after a verified successful
processing — while every existing workflow (URL import, ClipsAI, FFmpeg,
Studio, manual export, history, Postiz) keeps working untouched.

## Constraints carried into every phase

- No new downloader/analyser/renderer. Reuse `auto_clips`, `download`, `exports`.
- Tokens in Windows Credential Manager only, never SQLite/frontend/logs.
- No Google password handling; official OAuth 2.0 loopback flow, official API.
- Default privacy `unlisted`; public only by explicit user action.
- Deletions are opt-in, disabled by default, and bounded to managed folders.
- Migrations additive; no existing row, clip, source or export is rewritten.
- No commit, push, tag, reset or cleanup of the user's working tree.

## Phases

### Phase 1: Current-state inspection and report
**Status:** complete

### Phase 2: Persistence and settings foundation
**Status:** complete

- Migration 009 (`youtube_account`, `youtube_uploads`, `local_deleted_at` on
  `clip_exports`/`sources`), single-row account, `UNIQUE(export_id)` duplicate
  guard, restart recovery that keeps the resume offset and session URL.

### Phase 3: Metadata generation
**Status:** complete

- `youtube_metadata.rs`: evidence-only titles, descriptions, tags, category.
- Provider trait for a future AI backend; no cloud call in this build.
- Metadata persisted in `youtube_uploads` and reused on reopen.

### Phase 4: OAuth connection
**Status:** complete (real consent screen not exercised — no Google client)

- Loopback listener on `127.0.0.1:0`, PKCE S256, `state` validation, 5-minute
  timeout, `ShellExecuteW` hand-off, `channels.list?mine=true` identity check.
- Refresh/revoke/disconnect, channel-change notice, Credential Manager storage.

### Phase 5: Resumable upload and processing verification
**Status:** complete in code; no live upload performed (no credentials)

- `videos.insert?uploadType=resumable`, 8 MiB chunks, `Content-Range` resume,
  status probe (`bytes */total`), exponential backoff, quota/auth/validation
  classification, per-upload cancel, `videos.list` processing polling.

### Phase 6: Cleanup, storage report and UI
**Status:** complete

- Two independent opt-in switches, verified-only deletion, managed-root checks,
  history preserved, storage report, `YouTubePanel.tsx` queue UI.

### Phase 7: Verification
**Status:** complete for everything runnable offline

- Rust: 29 tests pass. Python: 126 pass, 1 skipped. Frontend build: pass.
  Release build + packaged binary: pass. Runtime checks in an isolated DB.
- Blocked: real OAuth + real upload + real cleanup, because this machine has no
  `BREAD_GOOGLE_CLIENT_ID`/`BREAD_GOOGLE_CLIENT_SECRET` and no Google account
  was touched.

## Errors encountered

| Error | Attempts | Resolution |
| --- | --- | --- |
| `cargo test` os error 32 (file in use) | 1 | Leftover `bread.exe` held the binary; terminated it. |
| Offline resolution missing `hyper-rustls` | 1 | Network to crates.io works; dropped `--offline`. |
| Truncated heredoc corrupted `storage.rs` tail | 1 | Restored 879 lines, moved the ledger to `youtube_store.rs`. |
| Tags/category swapped in row mapping | 1 | Fixed indices; added round-trip DB test. |
| `loop` arm returned `Result` instead of `break` | 1 | `break Ok(channel)`. |
