"""Smart reframe: face-aware, temporally consistent vertical framing.

The pipeline is deliberately small and honest:

1. :func:`analyze_clip` samples the clip's own source range with OpenCV (2–4
   frames per second, bounded memory), detects faces with the bundled MediaPipe
   BlazeFace model, and returns normalised observations plus scene-cut hints.
2. :func:`plan_trajectory` associates those detections into tracks, keeps one
   *active* subject with hysteresis so the camera does not ping-pong between two
   people, smooths the crop centre with a dead zone and a speed limit, and holds
   the last position through short detection gaps before easing back to centre.
3. :func:`sendcmd_text` turns the resulting keyframes into FFmpeg ``sendcmd``
   commands, which the existing renderer applies to its ``crop`` filter.

Everything here is CPU-only and sampling-based: detection runs a few times per
second, never per output frame, and no model is downloaded at runtime.

When no face is tracked for long enough the plan is reported as ``center`` and
the render really is a static centre crop — the system never claims that Smart
Reframe followed a subject it did not follow.
"""

from __future__ import annotations

import bisect
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import vision

KEYFRAME_FPS = 15.0
DEFAULT_CROP_ASPECT = 9 / 16


class ReframeUnavailable(RuntimeError):
    """Raised when the optional vision stack cannot analyse this clip."""


@dataclass(frozen=True)
class Settings:
    """Tunable Smart Reframe behaviour. Defaults target a talking-head clip."""

    analysis_fps: float = 3.0
    keyframe_fps: float = KEYFRAME_FPS
    min_confidence: float = 0.5
    smoothing_seconds: float = 0.35
    dead_zone: float = 0.06
    max_speed: float = 0.45
    gap_hold_seconds: float = 0.8
    recenter_seconds: float = 1.4
    scene_threshold: float = 0.18
    switch_hold_frames: int = 8
    tracking_share_for_face_mode: float = 0.15
    sampling_max_dimension: int = 640

    @classmethod
    def from_config(cls, config: dict | None) -> "Settings":
        options = (config or {}).get("reels") or {}
        defaults = cls()
        values: dict[str, object] = {}
        numeric = {
            "analysis_fps": (options.get("sampling_fps"), 1.0, 8.0),
            "keyframe_fps": (options.get("keyframe_fps"), 5.0, 60.0),
            "smoothing_seconds": (options.get("smoothing_seconds"), 0.05, 3.0),
            "dead_zone": (options.get("dead_zone"), 0.0, 0.4),
            "max_speed": (options.get("max_speed"), 0.05, 2.0),
            "gap_hold_seconds": (options.get("gap_hold_seconds"), 0.0, 3.0),
            "scene_threshold": (options.get("scene_change_threshold"), 0.02, 1.0),
            "min_confidence": (options.get("min_confidence"), 0.1, 0.95),
        }
        for key, (raw, low, high) in numeric.items():
            if raw is None:
                continue
            try:
                values[key] = min(high, max(low, float(raw)))
            except (TypeError, ValueError):
                continue
        return cls(**{**defaults.__dict__, **values}) if values else defaults


@dataclass(frozen=True)
class Observation:
    """One detected face in normalised (0..1) frame coordinates."""

    cx: float
    cy: float
    width: float
    height: float
    score: float

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class Sample:
    """All faces seen in one sampled frame, with its clip-relative time."""

    t: float
    faces: tuple[Observation, ...]
    scene_cut: bool = False


@dataclass(frozen=True)
class Keyframe:
    t: float
    cx: float
    cy: float
    zoom: float
    confidence: float
    state: str


@dataclass(frozen=True)
class ReframePlan:
    mode: str
    keyframes: tuple[Keyframe, ...]
    fallback_reason: str | None
    frames_sampled: int
    faces_detected: int
    scene_cuts: int
    tracked_seconds: float
    elapsed_seconds: float
    crop_width: float = 1.0
    crop_height: float = 1.0

    @property
    def face_framing(self) -> bool:
        return self.mode == "face"

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "fallbackReason": self.fallback_reason,
            "framesSampled": self.frames_sampled,
            "facesDetected": self.faces_detected,
            "sceneCuts": self.scene_cuts,
            "trackedSeconds": round(self.tracked_seconds, 2),
            "elapsedMs": int(round(self.elapsed_seconds * 1000)),
        }


@dataclass
class _Track:
    cx: float
    cy: float
    width: float
    height: float
    score: float
    last_t: float
    hits: int = 1
    misses: int = 0
    vx: float = 0.0
    vy: float = 0.0

    def predict(self, t: float) -> tuple[float, float]:
        dt = min(1.0, max(0.0, t - self.last_t))
        return (
            min(1.0, max(0.0, self.cx + self.vx * dt)),
            min(1.0, max(0.0, self.cy + self.vy * dt)),
        )

    def update(self, face: Observation, t: float) -> None:
        dt = max(1 / 60.0, t - self.last_t)
        measured_vx = (face.cx - self.cx) / dt
        measured_vy = (face.cy - self.cy) / dt
        self.vx = 0.6 * self.vx + 0.4 * max(-2.0, min(2.0, measured_vx))
        self.vy = 0.6 * self.vy + 0.4 * max(-2.0, min(2.0, measured_vy))
        self.cx = face.cx
        self.cy = face.cy
        self.width = 0.7 * self.width + 0.3 * face.width
        self.height = 0.7 * self.height + 0.3 * face.height
        self.score = 0.7 * self.score + 0.3 * face.score
        self.last_t = t
        self.hits += 1
        self.misses = 0

    def miss(self) -> None:
        self.misses += 1
        self.vx *= 0.6
        self.vy *= 0.6


def _iou(track: _Track, face: Observation) -> float:
    left = max(track.cx - track.width / 2, face.cx - face.width / 2)
    right = min(track.cx + track.width / 2, face.cx + face.width / 2)
    top = max(track.cy - track.height / 2, face.cy - face.height / 2)
    bottom = min(track.cy + track.height / 2, face.cy + face.height / 2)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = track.width * track.height + face.area - intersection
    return intersection / union if union > 0 else 0.0


def _valid_faces(faces: tuple[Observation, ...]) -> tuple[Observation, ...]:
    return tuple(
        face for face in faces
        if math.isfinite(face.cx) and math.isfinite(face.cy)
        and math.isfinite(face.width) and math.isfinite(face.height)
        and face.width > 0 and face.height > 0
    )


def _rank(track: _Track, crop_width: float) -> float:
    persistence = min(1.0, track.hits / 6.0)
    size = min(1.0, track.width / max(1e-3, crop_width))
    return 0.55 * persistence + 0.30 * track.score + 0.15 * size


def _static_plan(duration: float, settings: Settings, reason: str | None,
                 frames: int = 0, faces: int = 0, scene_cuts: int = 0,
                 elapsed: float = 0.0, crop_width: float = 1.0,
                 crop_height: float = 1.0) -> ReframePlan:
    duration = max(0.1, duration)
    keyframes = (
        Keyframe(0.0, 0.5, 0.5, 1.0, 0.0, "center"),
        Keyframe(duration, 0.5, 0.5, 1.0, 0.0, "center"),
    )
    return ReframePlan(
        mode="center", keyframes=keyframes, fallback_reason=reason,
        frames_sampled=frames, faces_detected=faces, scene_cuts=scene_cuts,
        tracked_seconds=0.0, elapsed_seconds=elapsed,
        crop_width=crop_width, crop_height=crop_height,
    )


def plan_trajectory(samples: list[Sample], duration_seconds: float,
                    crop_width: float = DEFAULT_CROP_ASPECT,
                    settings: Settings | None = None,
                    crop_height: float = 1.0,
                    elapsed_seconds: float = 0.0) -> ReframePlan:
    """Turn sampled detections into a smoothed, bounded crop trajectory."""
    settings = settings or Settings()
    duration = max(0.1, float(duration_seconds))
    crop_width = min(1.0, max(0.05, float(crop_width)))
    crop_height = min(1.0, max(0.05, float(crop_height)))
    half_width = crop_width / 2.0
    half_height = crop_height / 2.0
    usable = [
        (sample, _valid_faces(sample.faces)) for sample in samples
    ]
    faces_total = sum(len(faces) for _, faces in usable)
    if not samples or faces_total == 0:
        return _static_plan(
            duration, settings,
            "no_face_detected" if samples else "no_frames_sampled",
            frames=len(samples), faces=faces_total,
            scene_cuts=sum(1 for sample in samples if sample.scene_cut),
            elapsed=elapsed_seconds, crop_width=crop_width, crop_height=crop_height,
        )

    tracks: list[_Track] = []
    active: _Track | None = None
    challenger_frames = 0
    cx = 0.5
    cy = 0.5
    last_desired: tuple[float, float] | None = None
    last_desired_t = 0.0
    scene_cuts = 0
    tracked_seconds = 0.0
    trail: list[tuple[float, float, float, float, str]] = []

    previous_t = samples[0].t
    for sample, faces in usable:
        t = max(0.0, float(sample.t))
        if sample.scene_cut:
            scene_cuts += 1
            # A cut invalidates identity; drop the tracks but keep the camera
            # where it is, so a cut never produces a jump.
            tracks = []
            active = None
            challenger_frames = 0
        dt = max(1.0 / max(1.0, settings.analysis_fps), t - previous_t)
        previous_t = t

        available = list(tracks)
        matched: list[_Track] = []
        for face in sorted(faces, key=lambda item: item.score, reverse=True):
            best: _Track | None = None
            best_cost = 0.85
            for track in available:
                predicted_x, predicted_y = track.predict(t)
                distance = math.hypot(face.cx - predicted_x, face.cy - predicted_y)
                cost = 0.65 * (distance / max(0.02, crop_width)) + 0.35 * (1.0 - _iou(track, face))
                if cost < best_cost:
                    best_cost, best = cost, track
            if best is None:
                created = _Track(
                    cx=face.cx, cy=face.cy, width=face.width, height=face.height,
                    score=face.score, last_t=t,
                )
                tracks.append(created)
                available.append(created)
                matched.append(created)
            else:
                best.update(face, t)
                available.remove(best)
                matched.append(best)
        for track in tracks:
            if not any(track is item for item in matched):
                track.miss()

        alive = [track for track in tracks if track.misses <= 3]
        tracks = alive
        best_track = max(alive, key=lambda track: _rank(track, crop_width)) if alive else None

        if best_track is not None:
            if active is None or active not in alive:
                active = best_track
                challenger_frames = 0
            elif best_track is not active:
                # Hysteresis: a different face has to dominate for several
                # samples before the camera switches subject.
                if _rank(best_track, crop_width) > _rank(active, crop_width) * 1.25:
                    challenger_frames += 1
                    if challenger_frames >= settings.switch_hold_frames:
                        active = best_track
                        challenger_frames = 0
                else:
                    challenger_frames = 0
            else:
                challenger_frames = 0

        desired_x = desired_y = None
        state = "fallback"
        confidence = 0.0
        if active is not None:
            predicted_x, predicted_y = active.predict(t)
            if active.misses == 0:
                desired_x, desired_y = active.cx, active.cy
                state = "tracking"
                confidence = active.score
            elif t - active.last_t <= settings.gap_hold_seconds:
                desired_x, desired_y = predicted_x, predicted_y
                state = "holding"
                confidence = active.score * 0.6
        if desired_x is None and last_desired is not None and t - last_desired_t <= settings.gap_hold_seconds:
            desired_x, desired_y = last_desired
            state = "holding"
            confidence = 0.2
        if desired_x is None:
            desired_x, desired_y = 0.5, 0.5
            state = "fallback"

        if state in ("tracking", "holding") and abs(desired_x - cx) <= settings.dead_zone * crop_width:
            desired_x = cx
        if state in ("tracking", "holding") and abs(desired_y - cy) <= settings.dead_zone * crop_height:
            desired_y = cy

        smoothing = settings.recenter_seconds if state == "fallback" else settings.smoothing_seconds
        alpha = 1.0 - math.exp(-dt / max(0.05, smoothing))
        max_step = settings.max_speed * dt
        step_x = max(-max_step, min(max_step, (desired_x - cx) * alpha))
        step_y = max(-max_step, min(max_step, (desired_y - cy) * alpha))
        cx = min(1.0 - half_width, max(half_width, cx + step_x))
        cy = min(1.0 - half_height, max(half_height, cy + step_y))

        last_desired = (desired_x, desired_y)
        last_desired_t = t
        if state == "tracking":
            tracked_seconds += dt
        trail.append((t, cx, cy, confidence, state))

    tracked_share = tracked_seconds / duration if duration > 0 else 0.0
    if tracked_share < settings.tracking_share_for_face_mode:
        return _static_plan(
            duration, settings, "tracking_too_sparse", frames=len(samples),
            faces=faces_total, scene_cuts=scene_cuts, elapsed=elapsed_seconds,
            crop_width=crop_width, crop_height=crop_height,
        )

    keyframes = _resample(trail, duration, settings.keyframe_fps, half_width, half_height)
    return ReframePlan(
        mode="face", keyframes=tuple(keyframes), fallback_reason=None,
        frames_sampled=len(samples), faces_detected=faces_total,
        scene_cuts=scene_cuts, tracked_seconds=tracked_seconds,
        elapsed_seconds=elapsed_seconds, crop_width=crop_width,
        crop_height=crop_height,
    )


def _resample(trail: list[tuple[float, float, float, float, str]], duration: float,
              fps: float, half_width: float, half_height: float) -> list[Keyframe]:
    """Linear interpolation between smoothed samples, at a steady keyframe rate."""
    fps = max(1.0, min(60.0, fps))
    times = [index / fps for index in range(int(math.floor(duration * fps)) + 1)]
    if times[-1] < duration:
        times.append(duration)
    sample_times = [entry[0] for entry in trail]
    keyframes: list[Keyframe] = []
    for time_value in times:
        right = bisect.bisect_right(sample_times, time_value)
        if right <= 0:
            left_index = right_index = 0
            mix = 0.0
        elif right >= len(trail):
            left_index = right_index = len(trail) - 1
            mix = 0.0
        else:
            left_index, right_index = right - 1, right
            span = sample_times[right_index] - sample_times[left_index]
            mix = 0.0 if span <= 0 else (time_value - sample_times[left_index]) / span
        left = trail[left_index]
        right_entry = trail[right_index]
        cx = min(1.0 - half_width, max(half_width, left[1] + (right_entry[1] - left[1]) * mix))
        cy = min(1.0 - half_height, max(half_height, left[2] + (right_entry[2] - left[2]) * mix))
        confidence = left[3] + (right_entry[3] - left[3]) * mix
        state = right_entry[4] if mix > 0.5 else left[4]
        keyframes.append(Keyframe(
            t=round(time_value, 3), cx=round(cx, 6), cy=round(cy, 6),
            zoom=1.0, confidence=round(max(0.0, min(1.0, confidence)), 4), state=state,
        ))
    return keyframes


def _crop_offset(center: float, frame_size: int, crop_size: int) -> int:
    limit = max(0, frame_size - crop_size)
    offset = int(round(center * frame_size - crop_size / 2.0))
    offset = max(0, min(limit, offset))
    if offset % 2:
        offset = max(0, offset - 1)
    return offset


def sendcmd_text(plan: ReframePlan, frame_width: int, frame_height: int,
                 crop_width: int, crop_height: int,
                 target: str = "crop@breadcrop") -> str:
    """FFmpeg ``sendcmd`` commands that move ``crop`` along the trajectory."""
    frame_width = max(2, int(frame_width))
    frame_height = max(2, int(frame_height))
    crop_width = max(2, min(frame_width, int(crop_width)))
    crop_height = max(2, min(frame_height, int(crop_height)))
    if all(
        abs(keyframe.cx - 0.5) < 1e-6 and abs(keyframe.cy - 0.5) < 1e-6
        for keyframe in plan.keyframes
    ):
        # A centred, static plan is exactly what the plain crop already does.
        return ""
    lines: list[str] = []
    last_x: int | None = None
    last_y: int | None = None
    for keyframe in plan.keyframes:
        x = _crop_offset(keyframe.cx, frame_width, crop_width)
        y = _crop_offset(keyframe.cy, frame_height, crop_height)
        if x == last_x and y == last_y:
            continue
        timestamp = f"{max(0.0, keyframe.t):.3f}"
        if x != last_x:
            lines.append(f"{timestamp} {target} x {x};")
        if y != last_y:
            lines.append(f"{timestamp} {target} y {y};")
        last_x, last_y = x, y
    return "\n".join(lines) + ("\n" if lines else "")


def write_sendcmd(plan: ReframePlan, frame_width: int, frame_height: int,
                  crop_width: int, crop_height: int, destination: Path) -> bool:
    """Write the command file; returns False when a static crop suffices."""
    text = sendcmd_text(plan, frame_width, frame_height, crop_width, crop_height)
    if not text:
        return False
    destination.write_text(text, encoding="utf-8")
    return True


def _open_capture(cv2, source: str):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ReframeUnavailable("OpenCV could not open this recording for reframing.")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def _clamp01(value: float) -> float:
    return 0.0 if value != value else min(1.0, max(0.0, value))


def analyze_clip(source: str, info: dict, start_ms: int, end_ms: int,
                 settings: Settings | None = None,
                 cancelled: threading.Event | None = None,
                 crop_width: float | None = None,
                 crop_height: float | None = None) -> ReframePlan:
    """Sample the clip, detect faces and build its reframe plan.

    Raises :class:`ReframeUnavailable` when the vision stack or model cannot be
    used; the renderer then falls back to a centre crop and records the reason.
    """
    settings = settings or Settings()
    if not vision.vision_available():
        raise ReframeUnavailable(
            "MediaPipe/OpenCV are not installed, so Smart Reframe cannot run. "
            "Install worker/requirements-vision.txt."
        )
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ReframeUnavailable(f"OpenCV could not be imported: {exc}") from exc

    start_ms = max(0, int(start_ms))
    end_ms = max(start_ms + 1, int(end_ms))
    duration = (end_ms - start_ms) / 1000.0
    interval_ms = 1000.0 / max(0.5, settings.analysis_fps)
    started = time.monotonic()

    display_width = int(info.get("display_width") or info.get("width") or 0)
    display_height = int(info.get("display_height") or info.get("height") or 0)
    # Frames are decoded already rotated (see _open_capture), so the display
    # size is the coordinate space both face boxes and crop windows live in.
    if crop_width is None or crop_height is None:
        crop_width = DEFAULT_CROP_ASPECT
        crop_height = 1.0
        if display_width > 0 and display_height > 0:
            target = 9 / 16
            source_ratio = display_width / display_height
            if source_ratio >= target:
                crop_width = target * display_height / display_width
                crop_height = 1.0
            else:
                crop_width = 1.0
                crop_height = display_width / target / display_height

    samples: list[Sample] = []
    detection_errors = 0
    previous_gray = None
    previous_timestamp = -1
    capture = _open_capture(cv2, source)
    detector_cm = None
    detector = None
    try:
        detector_cm = vision.face_detector(
            running_mode="VIDEO", min_confidence=settings.min_confidence)
        detector = detector_cm.__enter__()
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        if not (5.0 <= fps <= 240.0):
            fps = 30.0
        capture.set(cv2.CAP_PROP_POS_MSEC, float(start_ms))
        next_sample_ms = float(start_ms)
        grabs = 0
        max_grabs = int((end_ms - start_ms) / 1000.0 * fps * 1.5) + 120
        while grabs < max_grabs:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Export cancelled.")
            if not capture.grab():
                break
            grabs += 1
            position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if position_ms <= 0:
                frame_index = float(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0.0)
                position_ms = frame_index / fps * 1000.0
            if position_ms > end_ms + 250:
                break
            if position_ms < start_ms - 250:
                continue
            if position_ms < next_sample_ms:
                continue
            next_sample_ms = position_ms + interval_ms
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            if width < 2 or height < 2:
                continue
            scale = min(1.0, settings.sampling_max_dimension / float(max(width, height)))
            if scale < 1.0:
                small = cv2.resize(
                    frame, (max(2, int(width * scale)), max(2, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                small = frame
            small_height, small_width = small.shape[:2]
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            scene_cut = False
            if previous_gray is not None and previous_gray.shape == gray.shape:
                difference = float(np.mean(np.abs(gray.astype(np.int16) - previous_gray))) / 255.0
                scene_cut = difference > settings.scene_threshold
            previous_gray = gray.astype(np.int16)
            timestamp = max(previous_timestamp + 1, int(round(position_ms)))
            previous_timestamp = timestamp
            try:
                boxes = vision.detect_faces(detector, small, timestamp_ms=timestamp)
                detection_errors = 0
            except Exception:
                detection_errors += 1
                if detection_errors >= 10:
                    raise ReframeUnavailable(
                        "Face detection failed repeatedly on this recording.")
                continue
            faces: list[Observation] = []
            for box in boxes:
                if box.width <= 1 or box.height <= 1:
                    continue
                face = Observation(
                    cx=_clamp01((box.x + box.width / 2.0) / small_width),
                    cy=_clamp01((box.y + box.height / 2.0) / small_height),
                    width=min(1.0, box.width / small_width),
                    height=min(1.0, box.height / small_height),
                    score=_clamp01(box.score),
                )
                if face.width < 0.01 or face.height < 0.01:
                    continue
                faces.append(face)
            faces.sort(key=lambda item: item.score, reverse=True)
            samples.append(Sample(
                t=max(0.0, (position_ms - start_ms) / 1000.0),
                faces=tuple(faces), scene_cut=scene_cut,
            ))
    finally:
        if detector_cm is not None:
            detector_cm.__exit__(None, None, None)
        capture.release()

    return plan_trajectory(
        samples, duration, crop_width=crop_width, crop_height=crop_height,
        settings=settings, elapsed_seconds=time.monotonic() - started,
    )


__all__ = [
    "Keyframe", "Observation", "ReframePlan", "ReframeUnavailable", "Sample",
    "Settings", "analyze_clip", "plan_trajectory", "sendcmd_text", "write_sendcmd",
]
