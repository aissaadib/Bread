"""MediaPipe Face Detector plumbing for smart reframing.

Phase 1 of smart reframing has to keep faces inside a vertical crop. This module
is the dependency boundary for that work: it resolves Bread's bundled BlazeFace
model, builds a MediaPipe Tasks ``FaceDetector`` and returns plain bounding
boxes. Face tracking, crop planning and FFmpeg rendering are deliberately not
part of it.

MediaPipe and OpenCV are imported lazily so the transcription, analysis and
export workers never pay for them, and so a machine without the optional vision
stack gets a reportable error instead of an import crash.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from . import models

#: Bundled model file name, resolved through :func:`models.find_face_detector_model`.
FACE_DETECTOR_MODEL = models.FACE_DETECTOR_MODEL

#: SHA-256 of the official ``blaze_face_short_range.tflite`` (float16, latest).
#: Verified against ``https://storage.googleapis.com/mediapipe-models``.
FACE_DETECTOR_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"

#: MediaPipe's own default; faces below this score are not interesting to a crop.
DETECTION_CONFIDENCE = 0.5


class VisionUnavailable(RuntimeError):
    """Raised when the optional vision stack or the bundled model is missing."""


@dataclass(frozen=True)
class FaceBox:
    """A detected face in pixel coordinates of the frame that produced it."""

    x: int
    y: int
    width: int
    height: int
    score: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_dict(self) -> dict[str, float]:
        return {
            "x": self.x, "y": self.y, "width": self.width, "height": self.height,
            "score": self.score,
        }


def vision_available() -> bool:
    """True when both ``mediapipe`` and ``cv2`` can be imported."""
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except Exception:
        return False
    return True


def require_face_detector_model() -> Path:
    path = models.find_face_detector_model()
    if path is None:
        raise VisionUnavailable(
            "The face-detection model is missing. Install "
            f"{FACE_DETECTOR_MODEL} under .models/face-detector/ (or set "
            "BREAD_MODELS_DIR). Bread never downloads models at runtime."
        )
    if model_checksum(path) != FACE_DETECTOR_SHA256:
        raise VisionUnavailable(
            f"{path} does not match the expected checksum; reinstall the model "
            "from the official MediaPipe model card."
        )
    return path


def model_checksum(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detector_options(model_path: Path | str | None = None,
                     running_mode: str = "IMAGE",
                     min_confidence: float = DETECTION_CONFIDENCE):
    """Build ``FaceDetectorOptions`` for the bundled model.

    ``running_mode`` is ``"IMAGE"`` for sampled stills, ``"VIDEO"`` for
    monotonically timestamped frames, or ``"LIVE_STREAM"`` for a camera. CPU is
    the only delegate that works on Windows, so none is requested.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    resolved = Path(model_path) if model_path else require_face_detector_model()
    return vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(resolved)),
        running_mode=getattr(vision.RunningMode, running_mode),
        min_detection_confidence=min_confidence,
    )


@contextmanager
def face_detector(model_path: Path | str | None = None,
                  running_mode: str = "IMAGE",
                  min_confidence: float = DETECTION_CONFIDENCE) -> Iterator[object]:
    """Open a ``FaceDetector`` and always release its native resources."""
    from mediapipe.tasks.python import vision

    options = detector_options(model_path, running_mode, min_confidence)
    detector = vision.FaceDetector.create_from_options(options)
    try:
        yield detector
    finally:
        detector.close()


def _to_mediapipe_image(frame_bgr):
    import cv2
    import mediapipe as mp
    import numpy as np

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def detect_faces(detector, frame_bgr, timestamp_ms: int | None = None) -> list[FaceBox]:
    """Detect faces in one BGR frame and return pixel-space bounding boxes.

    ``timestamp_ms`` is required in ``VIDEO``/``LIVE_STREAM`` mode and must
    increase between calls; it is ignored in ``IMAGE`` mode.
    """
    image = _to_mediapipe_image(frame_bgr)
    result = detector.detect(image) if timestamp_ms is None else detector.detect_for_video(image, int(timestamp_ms))
    boxes: list[FaceBox] = []
    for detection in result.detections or []:
        box = detection.bounding_box
        score = float(detection.categories[0].score) if detection.categories else 0.0
        boxes.append(FaceBox(box.origin_x, box.origin_y, box.width, box.height, score))
    boxes.sort(key=lambda face: face.score, reverse=True)
    return boxes
