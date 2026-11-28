# Progress log

## Session 1 — inspection

- Read `lib.rs`, `storage.rs`, `postiz.rs`, `credentials.rs`, migrations 001–008,
  `types.ts`, `PostizPanel.tsx`, `App.tsx`, `package.json`, `tauri.conf.json`,
  `Cargo.toml`.
- Branch `feature/reels-format-verification`, HEAD `d88b4b4`, 70 changed paths,
  nothing committed.

## Session 2 — implementation

### Decisions

| Decision | Why |
| --- | --- |
| Native Rust HTTP (`reqwest` + rustls) | OAuth material must never reach a Python worker or a command line. |
| `youtube_store.rs` beside `storage.rs` | Same `Database`, same connection, no 400-line growth in the schema module. |
| `UNIQUE(export_id)` | Structural duplicate-upload guard, independent of UI state. |
| Local-only metadata | Bread has no configured AI provider after the ClipsAI switch; the trait is the seam. |
| Verified-only deletion | Upload succeeded + processing confirmed + path inside a managed root + matches `clip_exports.output_path`. |
| `upload_url`/`bytes_sent` persisted | A restart or retry resumes the same remote transfer instead of a second video. |

### Commands and results

| Command | Result |
| --- | --- |
| `cargo test --release youtube_metadata` (stubs) | 8 failed, "not yet implemented" (red) |
| `cargo test --release` (final) | **29 passed**, 0 failed |
| `python -m unittest discover -s worker/tests -t .` | **126 passed**, 1 skipped (76.9 s) |
| `npm run build` | pass (295.99 kB JS, 56.74 kB CSS) |
| `npm run tauri build -- --no-bundle` | pass, `target/release/bread.exe` rebuilt with embedded assets |

### Runtime checks (isolated `BREAD_DATA_DIR`, copy of a real clip database)

- Migration applied: `PRAGMA user_version` = 9, `youtube_uploads` rows created.
- `youtube_state`: `configured=false`, `connected=false`, privacy `unlisted`,
  both cleanup switches off.
- `youtube_queue`: 2 rendered clips, generated title from the clip sentence,
  8 evidence tags, category `22`, description with source attribution.
- Refusals verified: cleanup on a draft, source cleanup while disabled, a
  101-character title, upload without a channel.
- UI: panel opens, shows the Google setup form when unconfigured and the full
  queue (channel card, settings, privacy select, video previews, Review fields,
  storage line) when a channel row exists. Verified by reading the rendered DOM
  over WebView2 CDP, not by screenshot.

### Deliberately not done

- No real Google consent, upload or cleanup: no client credentials exist on this
  machine (`BREAD_GOOGLE_CLIENT_ID`/`_SECRET` unset) and no Google account was
  touched. Every network path is therefore unverified against the live API.
- The "connected channel" render check used a synthetic `youtube_account` row in
  a disposable database; it proves layout, not authorization.
