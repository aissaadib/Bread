# Smart Reels: dynamic framing, subtitles and the 60 second limit

This document describes the automatic Reel export that runs inside Bread's
existing one-click pipeline: paste a link → yt-dlp download → Faster-Whisper
transcription → ClipsAI topic segmentation → **duration trim → Smart Reframe →
burned captions → FFmpeg render → verified 1080×1920 MP4**.

It is the implementation companion to
[`SMART_REFRAME_ENVIRONMENT.md`](SMART_REFRAME_ENVIRONMENT.md), which covers the
MediaPipe/OpenCV environment and the model asset.

Nothing here is a second pipeline: the same `auto_clips.rs` job, the same
`clipper_worker.py`, the same `export_worker.py` and the same FFmpeg renderer are
used. ClipsAI still decides *which* moments are highlights; Smart Reframe only
decides *how* those moments are framed.

## 1. The 60 second hard maximum

A Reel is `0 < duration ≤ 60 s`. The limit is enforced at three independent
points, so no single bug or stale setting can produce a longer file:

| Stage | Where | Behaviour |
| --- | --- | --- |
| Candidate generation | `worker/bread_worker/analysis.py` | `maximum_ms = min(boundaries.max_clip_ms, duration.max_reel_ms(config))`, i.e. never more than 60 000 ms |
| Request validation | `src-tauri/src/logic.rs`, `src-tauri/src/exports.rs` | `MAX_CLIP_SECONDS = 60`; `maxDurationSeconds` is clamped to `1..=60` before it reaches the worker |
| Render boundary | `worker/bread_worker/export.py` | range clamped to the limit, encode length capped at `limit − 0.10 s`, then **FFprobe re-checks the finished file** and fails the clip if `duration > limit + 0.02` |

The internal maximum is configurable in `worker/config.json` under
`reels.max_duration_seconds`, clamped to 5–60 seconds; configuration can lower it
but never raise it above 60. The UI has no field that can raise it.

The 0.10 s encode margin exists because an encoder finishes on a frame boundary:
a 60.000 s request can otherwise produce a 60.033 s file at 30 fps. The measured
result of a 60 s request is **59.900 s** on this machine.

## 2. Trimming strategy (`worker/bread_worker/duration.py`)

ClipsAI topics can be minutes long. Truncating one at an arbitrary timestamp cuts
sentences in half, so `trim_to_limit()` selects a coherent window instead:

1. **Sentence windows.** For every sentence, take the longest run of whole
   sentences that still fits under the limit (plus 120 ms padding).
2. **Word windows.** Every word start also seeds a window, so a single sentence
   longer than the limit can still be split on word boundaries.
3. **Peak anchor.** A window centred on the candidate's detected peak is added as
   a last resort, which is what a recording without a usable transcript gets.
4. **Scoring.** `0.50 × speech coverage + 0.25 × sentence completeness +
   0.15 × word density + 0.10 × proximity to the peak`, with a small bonus when
   the window ends on `. ! ?`. The densest complete run wins, which is why a
   highlight at 1:35 is not replaced by 60 seconds of silence at 0:00.
5. **Tighten and snap.** Trailing/leading silence longer than 300 ms is dropped
   and edges snap to word boundaries within 200 ms.

A candidate is **rejected with no Reel** when no window can be produced (for
example a speechless topic), rather than exporting an empty or invalid file. The
candidate row records `duration_trimmed`, `original_start_ms`, `original_end_ms`
and an explanation mentioning the Reel limit.

Short sources are never stretched: a 4 second recording produces a 4 second Reel.

## 3. Face detection and tracking (`worker/bread_worker/reframe.py`)

### Frame analysis

* Only the selected clip's own source range is decoded (`cv2.VideoCapture`, seek
  to `start_ms`, `grab()` until `end_ms`). Frames are never all loaded at once.
* Sampling defaults to **3 fps** (configurable 1–8): a 60 s clip is ~180 frames,
  never 1 800.
* Frames are downscaled to at most 640 px on the long side before detection.
* One MediaPipe `FaceDetector` (`RunningMode.VIDEO`, CPU/XNNPACK) is opened per
  analysis and always released in a `finally` block.
* Boxes are converted to normalised 0–1 coordinates of the frame they were
  detected in, so landscape, portrait, rotated and downscaled sources all work:
  FFmpeg's autorotation and OpenCV's orientation handling both yield the same
  display-space fractions.
* A grayscale frame difference marks **scene cuts**.
* Invalid boxes (non-finite, zero or negative size) are discarded.

### Subject selection

Detections are associated to tracks by distance to the track's predicted centre
(velocity-smoothed) plus box IoU. Each track keeps hits, misses, confidence EMA
and size EMA.

The *active* subject is the highest-ranked live track
(`0.55 × persistence + 0.30 × confidence + 0.15 × face size relative to the crop`),
with **hysteresis**: a different face must outrank the current subject by 25 %
for 8 consecutive samples (≈2.7 s) before the camera switches. Two people talking
therefore do not make the framing ping-pong.

There is no speaker diarization in Bread's transcription, so speaker timing is
not used and no speaker identity is claimed.

### Smoothing and fallbacks

* Dead zone: movement smaller than 6 % of the crop width is ignored.
* Exponential smoothing with a 0.35 s time constant.
* Speed limit: **0.45 frame widths per second**, so the crop glides instead of
  teleporting.
* Detection gaps up to 0.8 s hold the last (predicted) position; longer gaps ease
  the crop back to centre over 1.4 s.
* A scene cut clears the track identities but keeps the camera where it is, so a
  cut never causes a jump.
* **Centre fallback:** if fewer than 15 % of samples are tracked, or no face is
  ever found, the plan is reported as `center` and the render is a static centre
  crop. `render_summary_json.fallbackReason` records `no_face_detected`,
  `tracking_too_sparse` or `vision_unavailable`. The system never claims face
  framing it did not do.

## 4. Crop trajectory and FFmpeg integration

The planner produces keyframes `{t, cx, cy, zoom, confidence, state}` at **15 fps**
(linear interpolation between 3 fps smoothed samples, then clamped into safe
bounds so the crop never leaves the frame). `zoom` is currently always 1.0: the
crop size is fixed to the 9:16 window and only its position moves.

`reframe.sendcmd_text()` converts the keyframes into an FFmpeg `sendcmd` script:

```
0.000 crop@breadcrop x 656;
0.067 crop@breadcrop x 658;
```

The renderer places the script before a named crop filter:

```
[0:v:0]sendcmd=f=crop.txt,crop@breadcrop=606:1080:0:0,scale=1080:1920:flags=lanczos[base]
```

This was verified against the installed FFmpeg (`n9.0.2`): a two-colour source
cropped from x=0 to x=438 shows the left colour before the command and the right
colour after it. Static plans (centre framing) emit no script and use the plain
`crop=w:h:x:y` filter. The script lives in the render's temporary directory and
is removed with it; nothing is written into the export folder except the MP4.

Everything else is preserved from the existing renderer: `-accurate_seek`,
audio mapping (`0:a:0?`), `libx264 -preset veryfast` with the configured CRF,
`+faststart`, progress parsing, cancellation, disk-space check, atomic rename of
the partial file, and maybe-audio metadata cleanup.

## 5. Subtitles

`captions.py` builds cues from the **existing** Faster-Whisper word timestamps in
the stored transcript — no second transcription pass.

* Word-level timing when words exist, sentence-level timing otherwise.
* Clip-relative conversion: `max(0, cue.start − clip_start)`, cues are clipped to
  the clip length and cues outside it are dropped.
* At most **6 words**, **22 characters per line**, **2 lines**, **2.6 s** per cue;
  a gap over 0.7 s or sentence punctuation flushes the cue.
* Explicit overlap resolution: a cue never outlives the next one, and cues
  shorter than 0.30 s are dropped.
* Styling: Arial Bold, font size 4.2 % of the canvas height, 3 px outline and
  1 px shadow (or an opaque box for the `clean`/“Boxed” preset), bottom-centred
  with `MarginV = 20 %` of the height — the lower-middle safe area, above the
  Reels/Shorts/TikTok bottom UI.
* `WrapStyle: 0` enables smart wrapping, so a long phrase cannot overflow the
  frame.
* Text is escaped for ASS (`\`, `{`, `}`), the file is written as UTF-8, and the
  filter references it by bare filename while FFmpeg runs with the temporary
  directory as its working directory — this avoids Windows drive-letter and space
  escaping entirely. A test burns captions from a folder named
  `out folder & more` with `100% & <ok>` text.

If captions are enabled but the transcript has no words inside the clip, the
render still succeeds with no captions and `captions_rendered` is `false`.

## 6. Configuration

`worker/config.json`:

```json
"reels": {
  "max_duration_seconds": 60,
  "captions": true,
  "caption_style": "bold",
  "smart_reframe": true,
  "sampling_fps": 3.0,
  "keyframe_fps": 15,
  "smoothing_seconds": 0.35,
  "dead_zone": 0.06,
  "max_speed": 0.45,
  "gap_hold_seconds": 0.8,
  "scene_change_threshold": 0.18
}
```

`max_duration_seconds` is clamped to 5–60. Numeric Smart Reframe values are
clamped to safe ranges in `reframe.Settings.from_config`, so a bad config degrades
to the defaults instead of crashing a render.

## 7. Data and UI

Migration `010_reel_render.sql` is additive: it adds `smart_reframe`,
`caption_style`, `framing_mode`, `framing_faces`, `captions_rendered`,
`final_duration_ms` and `render_summary_json` to `clip_exports`. Existing rows
read as “no render metadata” (`framing_mode` NULL, 0 faces, no captions) and keep
working in History and Retry; a migration test upgrades a v9 database in place and
checks the old row is untouched.

The automatic job's result rows now include the framing mode, face count, caption
state and **actual** duration. The UI shows them per clip (“9.4 s · Face framing ·
Captions”), and Studio shows the same for recent exports. Studio exposes compact
controls only:

* **Smart reframe** toggle (on by default, only for Fill screen), with the framing
  window below acting as the fallback centre;
* **Burn in captions** (on by default) and a **Bold / Boxed** style choice;
* clip boundaries capped at 60 seconds.

## 8. Performance (measured on this machine)

i7-12700H, 16 GB RAM, CPU-only vision stack, source 1280×720, clip length 60 s:

| Step | Measured |
| --- | --- |
| Smart Reframe analysis (175 frames, 3 fps) | **6.25 s** (≈0.10 s per clip second) |
| of which the planner itself (`reframeMs`) | **1.55 s** |
| FFmpeg render + FFprobe verification (1080×1920, veryfast, CRF 21) | **6.02 s total** |
| Output size | 18.9 MB for 60 s |

So the framing and render work adds roughly 12 seconds per 60 second Reel on this
CPU. Detection never runs per output frame and never touches the GPU.

## 9. Known limitations

* **Faces only.** The model is BlazeFace *short range*. It does not understand
  objects, gameplay, animation or slides, and it will not find a face that is
  tiny, turned away or very dark. Those clips get centre framing, honestly
  reported.
* **No speaker identification.** Bread has no diarization, so when two people are
  on screen the tracker follows the persistent/most confident face, not
  necessarily the one talking.
* **Captions can overlap a subject that fills the frame.** The caption band is the
  lower-middle 70–80 % area; a face that fills the entire 9:16 frame will overlap
  the lower part of the text. Real talking-head footage leaves room below the
  face.
* **No active-word highlight.** Word timestamps exist, but per-word karaoke
  styling was left out rather than shipped with unreliable synchronisation.
* **No zoom.** The crop size is fixed; only the position moves. Zooming would
  risk upscaling artefacts and is not needed for framing a face.
* **Rotation** relies on FFmpeg applying display rotation to filters and OpenCV
  decoding to display orientation, which is the behaviour of the installed
  versions; a source with broken rotation metadata may frame incorrectly and will
  still be reported as face framing only if faces were actually tracked.
* The 60 s limit is hard; shorter-than-60 s highlights are kept intact rather than
  padded, so the pipeline prefers complete 15–60 s moments.

## 10. How this was verified

* `worker/tests/test_reel_duration.py` — 15 s, exactly 60 s, >60 s, sentence
  boundaries, no transcript, very short source, rejection cases, config clamp.
* `worker/tests/test_smart_reframe.py` — centred/left/right face, two faces,
  detection loss, no faces, scene cut, portrait/landscape, invalid boxes, bounds,
  movement limit, dead zone, sendcmd syntax and static-plan behaviour.
* `worker/tests/test_captions.py` — timestamp conversion, overlap, clip bounds,
  punctuation, Unicode/apostrophes/braces, two-line wrapping, safe-area header,
  and a real burn-in from a folder with spaces and symbols.
* `worker/tests/test_reel_render.py` — a real 66 second recording with a face
  travelling across the frame and real transcribed speech: the export is capped at
  60 s, is 1080×1920 with audio, reports face framing, keeps the detected face
  inside the vertical frame at 2 s / 30 s / 56 s, burns captions into the
  lower-middle band, falls back to centre framing on a face-free clip, and does not
  stretch a 2 second source.
* `worker/tests/test_database_schema.py` — every migration applies and a v9
  database upgrades in place with its clips intact.
* `worker/tests/test_clipsai_engine.py` — a 120 s ClipsAI topic whose speech only
  exists after 60 s is trimmed to a ≤60 s window that starts after 50 s.
