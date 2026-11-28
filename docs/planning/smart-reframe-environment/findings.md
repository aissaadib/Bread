# Findings — smart reframe environment

All environment facts below were read from the machine on 2026-11-26, not assumed.

## Repository state (before changes)

- Branch `feature/reels-format-verification`, HEAD `d88b4b4`.
- 81 entries in `git status` before this task: 30 modified, 28 deleted (legacy AI
  stack), 23 untracked — including `docs/`, `worker/bread_worker/models.py` and
  the YouTube/ClipsAI work in progress.
- After this task: 86 entries (30 modified, 28 deleted, 28 untracked); the five
  new untracked paths are this task's `vision.py`, `diagnose_vision.py`,
  `requirements-vision.txt`, `test_vision_environment.py` and `fixtures/`.
- Untouched: no reset, no clean, no stash, no commit; HEAD still `d88b4b4` on
  `feature/reels-format-verification`.

## Python

- Worker interpreter: `D:\Bread\.venv\Scripts\python.exe`, **Python 3.12.16**
  (MSVC 1944, 64-bit). System Python is irrelevant to Bread.
- 53 packages installed; `numpy 2.5.5`, `protobuf 7.36.2`, `scipy 1.18.1`,
  `pillow 13.0.0`, `onnxruntime 1.32.0`, `torch 2.15.0+cpu`,
  `faster-whisper 1.2.1`, `ctranslate2 4.9.0`, `av 16.1.0`.
- `torch.cuda.is_available() == False`, `torch.version.cuda == None`.
- Requirements are split by feature: `worker/requirements-download.txt` (yt-dlp)
  and `worker/requirements-optional.txt` (Whisper/ClipsAI). A third file for the
  vision stack follows that convention.

## Computer vision (before)

- **No OpenCV distribution installed** (no `cv2`).
- **No MediaPipe installed.**
- No consumer of `cv2` anywhere in `worker/` or `src-tauri/`.

## FFmpeg

- `ffmpeg`/`ffprobe` on PATH: winget BtbN GPL build, `n9.0.2-17-g2a571b6068`.
- Not bundled in Tauri resources; the worker shells out to PATH.
- `crop` filter present; expression crop verified (`crop=w='ih*9/16':h='ih':x='(iw-ow)/2'` → 202×360 from 640×360).

## Hardware

- Intel Core i7-12700H, 20 logical cores, 15.7 GiB RAM.
- NVIDIA RTX 3050 Ti Laptop GPU, 4096 MiB, driver 610.60 (`nvidia-smi` works).
- Windows 11, project on `D:`.

## Models and resources

- `.models/faster-whisper-base.en/`, `.models/text-embedding/all-MiniLM-L6-v2/`.
- `BREAD_MODELS_DIR` exported by `run-bread.cmd`; discovery walks `.models`
  upward from cwd and from the worker package (`worker/bread_worker/models.py`).
- `tauri.conf.json` bundles each model directory explicitly.

## MediaPipe version research

- PyPI has 0.10.x **and** a 1.x line (1.0.0 → 1.2.3, released 2026-11-11).
- `pip install --dry-run mediapipe==0.10.21` wanted **numpy 1.26.4** (downgrade
  from 2.5.5), `scipy 1.17.1`, plus `jax`, `jaxlib`, `ml_dtypes` — a conflict
  risk for faster-whisper/sentence-transformers, and it is the legacy graph API.
- `pip install --dry-run mediapipe==1.2.3` changed **nothing** already installed;
  it only added mediapipe plus `opencv-contrib-python`, matplotlib/absl-py and
  small pure-python deps.
- `mp.solutions` was removed from the pip package in 0.10.30; the Tasks API
  (`mp.tasks.vision.FaceDetector`) is the supported interface.
- MediaPipe's GPU delegate is not supported on Windows; CPU/XNNPACK only.

## Model

- Official URL: `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite`
- 229 746 bytes; downloaded twice, both copies byte-identical.
- SHA-256 `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`.
- Model card states Apache-2.0.
- Detection on the official portrait fixture: **1 face, score 0.9219** (820×1024 image).

## Errors encountered

| Error | Attempts | Cause / fix |
| --- | --- | --- |
| `portrait.jpg` 404 on raw.githubusercontent | 1 | Test data moved; used the official `storage.googleapis.com/mediapipe-assets/portrait.jpg` instead |
| `ValueError: Task is not initialized with the video mode` | 1 | Diagnostic opened an IMAGE detector but called `detect_for_video`; opened it with `running_mode="VIDEO"` |
| `0 detections across 4 sampled frames` | 1 | Test clip used `force_original_aspect_ratio=increase,crop`, which cut the face out of the landscape frame; switched to `decrease` + `pad`, face then found at 0.805–0.825 |
| Test expected no model from another cwd | 1 | Resolver intentionally falls back to the checkout's `.models`; test rewritten to assert `BREAD_MODELS_DIR` precedence and checksum refusal |
