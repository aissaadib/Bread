# Smart reframe: environment setup

This document records the environment prepared for **Smart Reframe** — the
feature that keeps the relevant face inside a vertical 9:16 clip. The engine,
crop planner, FFmpeg integration, captions and the 60 second limit are now
implemented and documented in [`SMART_REFRAME.md`](SMART_REFRAME.md); this file
remains the reference for the dependencies, model asset and diagnostics.

## 1. Why MediaPipe

[Smarter reframing needs to know where faces are.](https://github.com/google-ai-edge/mediapipe)
MediaPipe's **Tasks API Face Detector** is the lightest option that satisfies
Bread's constraints:

- One small CPU model (224 KiB), no PyTorch/TensorFlow runtime, no JAX.
- Returns a pixel-space bounding box and a confidence score per face, plus six
  keypoints — enough to anchor a crop without a landmarks model.
- Ships `RunningMode.IMAGE`, `VIDEO` (monotonic timestamps, cheap tracking
  between detections) and `LIVE_STREAM`, so sampled-frame detection and a
  smoothed trajectory are both possible without a second library.
- Runs in ~2–4 ms per frame on this class of CPU, so analysing a 30-minute
  recording at 2 fps is seconds of work, not minutes, and it does not compete
  with Faster-Whisper by holding VRAM.

The deprecated legacy graph API (`mp.solutions.face_detection`) is **not** used:
it was removed from the pip package in 0.10.30, and 0.10.x additionally pins
`numpy<2` and pulls JAX/matplotlib graph dependencies that would conflict with
Bread's existing environment.

## 2. Why OpenCV

Bread's workers already shell out to FFmpeg for every render and decode, and
that stays the only *encoding* path. OpenCV is used only for what FFmpeg's CLI
cannot do conveniently:

- Decoding individual frames at arbitrary timestamps for detection (`VideoCapture`).
- Colour conversion and image preprocessing before MediaPipe.
- Rectangle drawing on temporary diagnostic frames.
- Integer box arithmetic (`cv2.dnn`-free, no contrib modules required) and, later,
  optional CPU tracking helpers such as `cv2.TrackerCSRT` if tracking between
  detections is wanted.

Only **one** distribution owns `cv2`: `opencv-contrib-python`. MediaPipe declares
that exact package as a dependency, so installing `opencv-python` alongside it
would produce the classic duplicate-`cv2` breakage. The contrib build is used as
the single owner rather than the plain build.

## 3. Exact versions

Installed into Bread's existing venv on 2026-11-26:

| Package | Version | Why |
| --- | --- | --- |
| `mediapipe` | 1.2.3 | Tasks-API-only release (2026-11-11), cp312 win_amd64 wheel |
| `opencv-contrib-python` | 4.14.0.94 | single `cv2` owner, required by mediapipe |
| `absl-py` | 2.5.1 | mediapipe dependency |
| `matplotlib` | 3.11.2 | mediapipe dependency (drawing utils) |
| `contourpy` / `cycler` / `fonttools` / `kiwisolver` / `pyparsing` / `python-dateutil` / `tzdata` | as resolved | matplotlib dependencies |
| `cffi` / `pycparser` | 2.1.1 / 3.12 | mediapipe dependency |
| `sounddevice` | 0.5.6 | mediapipe dependency (audio tasks) |

**Unchanged, deliberately:** `numpy 2.5.5`, `protobuf 7.36.2`, `scipy 1.18.1`,
`torch 2.15.0+cpu`, `faster-whisper 1.2.1`, `ctranslate2 4.9.0`, `av 16.1.0`.
Nothing was upgraded or downgraded; `pip install --dry-run` confirmed the
resolution touches no existing pin.

Pinned in [`worker/requirements-vision.txt`](../worker/requirements-vision.txt).

## 4. Python requirement

Bread's worker needs **Python 3.11+**; this environment is **3.12.16**
(`D:\Bread\.venv\Scripts\python.exe`, MSVC 64-bit). MediaPipe 1.2.3 publishes
cp312 Windows wheels, so the existing interpreter is used as-is. No Python
upgrade and no new virtual environment were introduced.

## 5. Model asset

| Field | Value |
| --- | --- |
| Model | BlazeFace short-range face detector (float16, "latest") |
| File | `blaze_face_short_range.tflite` |
| Location | `.models/face-detector/blaze_face_short_range.tflite` |
| Size | 229 746 bytes (224 KiB) |
| SHA-256 | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` |
| Source | `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite` |
| Model card | https://developers.google.com/edge/mediapipe/solutions/vision/face_detector |
| Model card (PDF) | https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf |
| License | Apache-2.0 — the model card states "Licensed under Apache License, Version 2.0"; redistribution with attribution is permitted |
| Architecture | BlazeFace SSD-like, 128×128 float16 input, ~275 FPS on a Pixel 2 CPU |
| Runtime | MediaPipe Tasks LiteRT (TFLite flatbuffer), CPU/XNNPACK |

Only the official Google model bucket was used. The checksum above was produced
by downloading the file twice and comparing both hashes and bytes; it is asserted
by `worker/bread_worker/vision.py` (`FACE_DETECTOR_SHA256`), the diagnostic and
the test suite.

### Installing / verifying the model

```bash
mkdir -p .models/face-detector
curl -fL -o .models/face-detector/blaze_face_short_range.tflite \
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
sha256sum .models/face-detector/blaze_face_short_range.tflite
# expect b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f
```

Bread never downloads models at runtime. A missing or modified model raises
`VisionUnavailable` with an actionable message instead of silently degrading.

### Model discovery

`worker/bread_worker/models.py::find_face_detector_model()` reuses the existing
model resolver, so the rules are identical to Faster-Whisper and the embedding
model:

1. `BREAD_MODELS_DIR` if set (packaged installs and tests),
2. a `.models` directory next to the current working directory, walking upward,
3. a `.models` directory next to the packaged worker, walking upward.

No absolute development path is involved. `run-bread.cmd` already exports
`BREAD_MODELS_DIR=%PROJECT_ROOT%\.models`, and the Tauri bundle copies
`.models/face-detector/` next to the packaged `worker/` folder.

## 6. Setup commands

```bash
# 1. Use Bread's own interpreter, never the system Python.
.venv/Scripts/python.exe -m pip install -r worker/requirements-vision.txt

# 2. Install the model (see section 5), then verify everything.
.venv/Scripts/python.exe worker/diagnose_vision.py
.venv/Scripts/python.exe worker/diagnose_vision.py --json

# 3. Focused tests.
.venv/Scripts/python.exe -m unittest worker.tests.test_vision_environment -v

# 4. Existing suites / builds must still pass.
.venv/Scripts/python.exe -m unittest discover -s worker/tests
npm run build
cd src-tauri && cargo test --release
```

## 7. Diagnostic

`worker/diagnose_vision.py` prints a pass/fail report and exits non-zero when a
**required** check fails. It covers Python (version, executable, architecture,
venv), computer vision (imports, versions, single `cv2` owner, model resolution,
readability, checksum, load/release), video (FFmpeg/FFprobe presence and
versions, crop filter, an FFmpeg crop driven by expressions, OpenCV frame
extraction), hardware (CPU, RAM, NVIDIA GPU, CUDA **without assuming it exists**),
resource validation (search roots, packaged layout, no hardcoded checkout path,
pinned requirements) and one end-to-end smoke pass (video → frames → detection →
boxes → drawn frame).

It is read-only for Bread: it never opens the database and only writes inside a
temporary directory it removes on exit. GPU/CUDA checks are reported as
informational and never fail the run.

## 8. CPU / GPU behaviour

- Detection runs on the CPU through MediaPipe's XNNPACK delegate. This is the
  only delegate that works: **MediaPipe's GPU delegate is not supported on
  Windows**, and CUDA is not available to Python here (`torch 2.15.0+cpu`,
  `torch.cuda.is_available() == False`). A CUDA-enabled torch build is *not*
  required and was not installed.
- The model is ~224 KiB and the detector holds a few MB. It is safe to keep one
  instance open while Faster-Whisper transcribes; it does not touch VRAM.
- Do not load multiple vision models at once and do not keep a detector alive
  between jobs — create it in a `with vision.face_detector() as d:` block and let
  it close.

## 9. Known compatibility limitations

- `mediapipe` 0.10.x is **not** usable in this environment: it pins `numpy<2`
  (would downgrade 2.5.5 → 1.26.4), pulls JAX, and only has the legacy graph API.
- MediaPipe's GPU delegate is unsupported on Windows; `BaseOptions(delegate=GPU)`
  is intentionally never set.
- `mp.solutions` does not exist in 1.2.3. Any sample using it must be ported to
  `mp.tasks.vision.FaceDetector`.
- Detection output is in the pixel space of the frame that was fed in. Callers
  must scale boxes when they sample downscaled frames or read EXIF-rotated media.
- OpenCV 4.14 contrib is one of two OpenCV lines the wheel supports; do not add
  `opencv-python` or `opencv-python-headless` later.
- The environment is verified on Windows 11 only, with FFmpeg from PATH.

## 10. Packaging

- `src-tauri/tauri.conf.json` bundles `../.models/face-detector/` to
  `.models/face-detector/`, the same pattern as the Faster-Whisper and embedding
  models.
- `worker/diagnose_vision.py`, `worker/bread_worker/vision.py` and
  `worker/requirements-vision.txt` are development/worker files;
  `bread_worker/` is already bundled wholesale.
- Python packages themselves are **not** bundled: like Faster-Whisper and ClipsAI,
  the vision stack is installed into the interpreter Bread chooses
  (`BREAD_PYTHON` → `.venv` → `%LOCALAPPDATA%\Python\bin` → `py -3`).
- Paths are resolved through `BREAD_MODELS_DIR` / upward `.models` discovery; no
  `D:\Bread\...` and no `CARGO_MANIFEST_DIR` is used for resource lookup.

## 11. What the environment provides

Implemented on top of this environment: `worker/bread_worker/reframe.py`
(frame sampling, tracking, crop trajectory, `sendcmd` output),
`worker/bread_worker/duration.py` (60 s coherent trimming) and the dynamic crop +
caption integration in `export.py` / `framing.py`. See
[`SMART_REFRAME.md`](SMART_REFRAME.md) for the behaviour, measurements and
limitations.

- `mediapipe` + OpenCV installed and importable in Bread's interpreter.
- Verified model asset with checksum enforced at load time.
- `worker/bread_worker/vision.py`: model resolution, `FaceBox`, `face_detector()`
  context manager (IMAGE/VIDEO/LIVE_STREAM), `detect_faces()` returning boxes.
- `worker/bread_worker/models.py::find_face_detector_model()` for packaged installs.
- Diagnostic and smoke test proving frames, video mode and confidence scores work.
- FFmpeg crop-with-expressions verified (`crop=w='ih*9/16':h='ih':x='(iw-ow)/2'`),
  which is the syntax the future renderer needs.

Still out of scope:

- Object, gameplay or slide detection. Framing is face-aware only.
- Speaker diarization. No speaker identity is inferred.
- Per-word caption highlighting and zoom changes.
