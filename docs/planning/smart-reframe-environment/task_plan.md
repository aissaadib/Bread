# Task plan — Smart reframe environment setup

## Objective

Prepare Bread's existing development environment for **Phase 1 of Smart
Reframing** (keeping faces inside vertical 9:16 clips): audit the environment,
install compatible MediaPipe + OpenCV, install and verify the face-detection
model, wire model discovery and packaging, add a diagnostic and a smoke test,
document everything. **Do not implement the reframe engine.**

### 阶段 1：Audit the existing environment
**状态：** complete

- Git branch/HEAD, full status, uncommitted changes.
- Python interpreter used by Bread's workers, venv, existing pins.
- OpenCV/MediaPipe presence, PyTorch/CUDA, FFmpeg/FFprobe.
- Model/resource directories, Tauri bundle config, worker launch.

### 阶段 2：Choose and install the vision stack
**状态：** complete

- Reject mediapipe 0.10.x (numpy<2 pin, JAX, legacy-only API).
- Install mediapipe 1.2.3 + a single cv2 owner, pinned.
- Prove no existing pin moves.

### 阶段 3：Model asset and discovery
**状态：** complete

- Official BlazeFace short-range float16 model into `.models/face-detector/`.
- Record size, SHA-256, source, license; enforce checksum at load time.
- Reuse the existing model resolver so packaged installs work.

### 阶段 4：Diagnostic and smoke test
**状态：** complete

- `worker/diagnose_vision.py` with pass/fail sections.
- `worker/tests/test_vision_environment.py` real-frame detection.

### 阶段 5：Packaging and documentation
**状态：** complete

- Bundle `.models/face-detector/` in `tauri.conf.json`.
- `docs/SMART_REFRAME_ENVIRONMENT.md`, `worker/requirements-vision.txt`.

### 阶段 6：Verification
**状态：** complete

- Diagnostic, vision tests, existing Python suite, frontend build, Rust tests.
- Recorded actual output in `progress.md`.

## Constraints

- Preserve branch, uncommitted changes, user data, Faster-Whisper, ClipsAI,
  YouTube integration, OAuth, upload/cleanup behaviour, FFmpeg rendering.
- No commit, push, merge, tag, release, or installed-app overwrite.
- CPU-first; no CUDA/PyTorch GPU install; no runtime model downloads.
