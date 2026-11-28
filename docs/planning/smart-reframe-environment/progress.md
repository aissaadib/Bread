# Progress — smart reframe environment

## Session 2026-11-26

### 1. Audit

- Branch `feature/reels-format-verification`, HEAD `d88b4b4`; 81 uncommitted
  entries left untouched.
- Worker Python `D:\Bread\.venv\Scripts\python.exe` 3.12.16, 53 packages.
- No OpenCV, no MediaPipe. FFmpeg/FFprobe 9.0.2 on PATH. `torch 2.15.0+cpu`,
  CUDA unavailable. RTX 3050 Ti (4096 MiB) visible to `nvidia-smi` only.

### 2. Dependency decision

- Dry-run of `mediapipe==0.10.21`: would downgrade numpy 2.5.5 → 1.26.4, scipy
  1.18.1 → 1.17.1, add jax/jaxlib. Rejected.
- Dry-run of `mediapipe==1.2.3` + `opencv-contrib-python==4.14.0.94`: adds only
  mediapipe, its single `cv2` owner and small pure-python deps.
- Installed with `.venv/Scripts/python.exe -m pip install mediapipe==1.2.3
  opencv-contrib-python==4.14.0.94`. Recorded in `worker/requirements-vision.txt`.

### 3. Model

- Downloaded `blaze_face_short_range.tflite` (229 746 B) twice from the official
  bucket; both copies byte-identical, SHA-256
  `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`.
- Placed at `.models/face-detector/`; added to `tauri.conf.json` bundle resources.
- Fixture `worker/tests/fixtures/portrait.jpg` (176 561 B) from
  `storage.googleapis.com/mediapipe-assets/`.

### 4. Files added / changed

Added:

- `worker/requirements-vision.txt`
- `worker/bread_worker/vision.py`
- `worker/diagnose_vision.py`
- `worker/tests/test_vision_environment.py`
- `worker/tests/fixtures/portrait.jpg`
- `docs/SMART_REFRAME_ENVIRONMENT.md`
- `docs/planning/smart-reframe-environment/{task_plan,findings,progress}.md`
- `.models/face-detector/blaze_face_short_range.tflite` (ignored by git)

Changed:

- `worker/bread_worker/models.py`: added `FACE_DETECTOR_DIRNAMES`,
  `FACE_DETECTOR_MODEL`, `find_face_detector_model()`.
- `src-tauri/tauri.conf.json`: one bundle resource entry.

No Rust source, no worker pipeline, no FFmpeg, no OAuth/YouTube file was modified.

### 5. Verification results

| Check | Command | Result |
| --- | --- | --- |
| Diagnostic | `.venv/Scripts/python.exe worker/diagnose_vision.py` | **exit 0**, `PASS: the smart-reframe vision environment is ready`; only CUDA and `BREAD_MODELS_DIR` reported as INFO |
| Vision tests | `python -m unittest worker.tests.test_vision_environment` | **6 tests OK** |
| Existing Python suite | `python -m unittest discover -s worker/tests` | **132 tests OK (1 skipped)**, 85.9 s |
| Frontend | `npm run build` | **exit 0**, 296.40 kB JS / 56.86 kB CSS (unchanged) |
| Rust tests | `cargo test --release` | **32 passed**, 0 failed |
| App build | `npm run tauri build -- --no-bundle` | **exit 0** |
| NSIS installer | `npm run tauri build -- --bundles nsis` | **exit 0**, 208.88 MiB; generated `installer.nsi` contains `CreateDirectory "$INSTDIR\.models\face-detector"` and `File /a "/oname=.models\face-detector\blaze_face_short_range.tflite"` |
| Discovery without env | cwd `C:\Windows`, `BREAD_MODELS_DIR` empty | resolves `D:\Bread\.models\face-detector\blaze_face_short_range.tflite` via the worker-package walk |

Face detection evidence: 4 detections across 4 sampled frames of the generated
clip, best score 0.805 (diagnostic); 0.825 in the ad-hoc probe, 0.9219 on the
820×1024 still. CPU/XNNPACK only.

Note: `bread.exe` was running during the first `cargo check`, which failed with
`os error 32` on linking. It was stopped, tests and builds were run, and it was
relaunched afterwards with the usual `BREAD_PYTHON`/`BREAD_DATA_DIR`/
`BREAD_MODELS_DIR` environment.

### 6. Not done (by design)

- No face tracking, crop planning, smoothing, FFmpeg reframe render, UI or DB
  changes.
- No commit, push, merge, tag or release; no installer executed.
- CUDA acceleration not claimed and not tested — it is unavailable
  (`torch.cuda.is_available() == False`).
