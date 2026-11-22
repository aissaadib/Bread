"""Sampled-frame extraction for image-capable providers.

This is *not* video understanding. Each analysed window contributes a few still
frames with their exact timestamps, and the prompt says so explicitly.
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any

from . import media

MAX_FRAME_BYTES = 900_000


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def frame_timestamps(window: dict[str, Any], count: int,
                     peak_ms: int | None = None) -> list[int]:
    """When to sample inside one window, in absolute recording milliseconds.

    Without a peak the frames are evenly spaced. With a peak (a local detector's
    candidate, or the centre of the window) one frame sits on the peak and the
    rest alternate around it with decreasing distance, so the moment that
    matters is sampled more densely than the context around it.
    """
    start = int(window["start_ms"])
    end = int(window["end_ms"])
    if end <= start:
        end = start + 1000
    count = max(1, count)
    if peak_ms is None:
        step = (end - start) / (count + 1)
        return [int(round(start + step * (index + 1))) for index in range(count)]

    peak = min(max(int(peak_ms), start + 1), end - 1)
    span = end - start
    instances = [peak]
    radius = span / (4.0 * count)
    for index in range(1, count):
        distance = radius * ((index + 1) // 2)
        instances.append(peak - distance if index % 2 else peak + distance)
    ordered = sorted({min(max(int(round(value)), start + 1), end - 1) for value in instances})
    while len(ordered) < count:
        # Dense windows can collapse onto the same millisecond; widen instead of
        # returning duplicate frames.
        extra = ordered[-1] + 1 if ordered else start + 1
        if extra >= end:
            extra = max(start + 1, ordered[0] - 1)
            if extra in ordered:
                break
        ordered = sorted(set(ordered) | {extra})
    return ordered[:count]


def extract_frames(source: str, info: dict[str, Any], window: dict[str, Any],
                   count: int, max_width: int = 640,
                   destination: Path | None = None,
                   peak_ms: int | None = None) -> list[dict[str, Any]]:
    """Cut representative JPEG frames out of one window of the recording.

    Each frame keeps its absolute timestamp, so the model's window-relative
    answer can be mapped back onto the untouched source recording.
    """
    width = int(info.get("display_width") or info.get("width") or 0)
    height = int(info.get("display_height") or info.get("height") or 0)
    if width < 2 or height < 2:
        raise media.MediaError("video_track_missing",
                               "The recording has no usable video dimensions.")
    target_width = min(max(240, int(max_width)), width)
    target_height = _even(target_width * height / width)
    frames: list[dict[str, Any]] = []
    timestamps = frame_timestamps(window, count, peak_ms)
    directory = destination
    temporary = None
    if directory is None:
        import tempfile

        temporary = tempfile.TemporaryDirectory(prefix="bread-frames-")
        directory = Path(temporary.name)
    try:
        for index, timestamp in enumerate(timestamps):
            path = directory / f"frame-{index:02d}.jpg"
            command = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{timestamp / 1000:.3f}", "-i", source,
                "-frames:v", "1",
                "-vf", f"scale={_even(target_width)}:{target_height}:flags=fast_bilinear",
                "-q:v", "6", "-f", "image2", str(path),
            ]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=90, check=False)
            if result.returncode != 0 or not path.is_file() or path.stat().st_size == 0:
                detail = (result.stderr or "").strip()[-300:]
                raise media.MediaError(
                    "frame_failed",
                    f"A sampled frame could not be extracted. {detail}".strip(),
                )
            if path.stat().st_size > MAX_FRAME_BYTES:
                raise media.MediaError(
                    "frame_too_large",
                    "A sampled frame is larger than the provider image limit.",
                )
            frames.append({
                "timestampMs": timestamp,
                "mime": "image/jpeg",
                "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                "width": _even(target_width),
                "height": target_height,
            })
            path.unlink(missing_ok=True)
        return frames
    finally:
        if temporary is not None:
            temporary.cleanup()
