"""Short-form Reel rendering built on the project's FFmpeg integration.

One export owns the whole Reel contract:

* the requested range is clamped to the hard 60 second limit (the renderer
  re-checks it with FFprobe after encoding, so no file can slip through),
* Smart Reframe analyses the clip's own range and drives a time-varying crop,
* burned-in captions are generated from the existing transcript,
* the finished file is verified for size, duration, resolution and audio before
  it is renamed into place.

The renderer never invents captions or a tracked subject: when the face plan
falls back to centre framing the returned metadata says so.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import captions, framing, reframe

MIN_CLIP_SECONDS = 1.0
MAX_REEL_SECONDS = 60.0
#: Encoders finish on a frame boundary, so the requested length is trimmed by
#: this much to guarantee FFprobe never reports more than the hard limit.
ENCODE_SAFETY_SECONDS = 0.10


class ExportError(RuntimeError):
    pass


class ExportCancelled(RuntimeError):
    pass


@dataclass
class RenderOptions:
    """Everything the renderer needs beyond the clip range and the source."""

    aspect: str = "vertical"
    mode: str = "crop"
    crop_x: float = 0.5
    crop_y: float = 0.5
    crf: int = 21
    captions: bool = True
    caption_style: str = "bold"
    smart_reframe: bool = True
    max_duration_seconds: float = MAX_REEL_SECONDS
    reels_config: dict = field(default_factory=dict)


@dataclass
class RenderedClip:
    path: str
    duration_ms: int
    width: int
    height: int
    framing_mode: str
    framing_faces: int
    scene_cuts: int
    captions_rendered: bool
    caption_cues: int
    fallback_reason: str | None
    reframe_ms: int
    trimmed_at_limit: bool

    def summary(self) -> dict:
        return {
            "framingMode": self.framing_mode,
            "framingFaces": self.framing_faces,
            "sceneCuts": self.scene_cuts,
            "captionsRendered": self.captions_rendered,
            "captionCues": self.caption_cues,
            "fallbackReason": self.fallback_reason,
            "reframeMs": self.reframe_ms,
            "trimmedAtLimit": self.trimmed_at_limit,
            "finalDurationMs": self.duration_ms,
            "width": self.width,
            "height": self.height,
        }


def _unique_destination(folder: Path, number: int) -> Path:
    """`clip_001.mp4`, `clip_002.mp4`, … never overwriting an existing file."""
    current = max(1, int(number))
    while True:
        destination = folder / f"clip_{current:03d}.mp4"
        partial = folder / f".clip_{current:03d}.partial.mp4"
        if not destination.exists() and not partial.exists():
            return destination
        current += 1


def _friendly_failure(stderr: str) -> str:
    text = stderr.strip()
    lowered = text.lower()
    if "no space left" in lowered or "not enough space" in lowered:
        return "The export failed because the output drive ran out of free space."
    if "invalid data found" in lowered or "error while decoding" in lowered:
        return "The recording could not be decoded at this timestamp. It may be damaged or use an unsupported codec."
    if "unknown encoder" in lowered:
        return "This FFmpeg build is missing the H.264 encoder required for export."
    if "permission denied" in lowered:
        return "The export folder cannot be written to. Choose another folder."
    detail = text[-500:].replace("\r", " ").replace("\n", " ").strip()
    return f"FFmpeg could not render this clip: {detail}" if detail else "FFmpeg could not render this clip."


def _check_disk_space(folder: Path, duration_seconds: float) -> None:
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return
    # Conservative 1080p veryfast budget plus headroom for the MP4 finalization.
    needed = int(duration_seconds * 3_000_000) + 120_000_000
    if free < needed:
        raise ExportError(
            f"Not enough free disk space in the export folder. "
            f"About {needed / 1_048_576:.0f} MB is required and {free / 1_048_576:.0f} MB is available."
        )


def _probe_output(path: Path) -> dict:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExportError(f"The rendered clip could not be verified: {exc}") from exc
    if result.returncode != 0:
        raise ExportError("The rendered clip could not be read back by FFprobe.")
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ExportError("FFprobe returned invalid metadata for the rendered clip.") from exc
    streams = data.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise ExportError("The rendered clip has no video stream.")
    try:
        duration = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    return {
        "duration": duration,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
    }


def _validate_range(start_ms: int, end_ms: int, duration_seconds: float,
                    limit_ms: int) -> tuple[int, int, bool]:
    maximum = max(1, int(round(duration_seconds * 1000)))
    start_ms = min(max(0, int(start_ms)), max(0, maximum - 1))
    end_ms = min(max(start_ms + 1, int(end_ms)), maximum)
    clamped = False
    if end_ms - start_ms > limit_ms:
        end_ms = start_ms + limit_ms
        clamped = True
    seconds = (end_ms - start_ms) / 1000.0
    if seconds < MIN_CLIP_SECONDS - 0.001:
        raise ExportError("Short-form clips must be at least 1 second long.")
    return start_ms, end_ms, clamped


def render_clip(source: str, info: dict, output_dir: str, title: str, number: int,
                start_ms: int, end_ms: int,
                options: RenderOptions,
                transcript: list[dict] | None,
                on_progress: Callable[[float], None],
                cancelled: threading.Event,
                on_started: Callable[[str], None] | None = None,
                on_stage: Callable[[str], None] | None = None) -> RenderedClip:
    folder = Path(output_dir)
    if not folder.is_dir():
        raise ExportError("The export folder is unavailable.")

    limit_seconds = min(MAX_REEL_SECONDS, max(1.0, float(options.max_duration_seconds)))
    limit_ms = int(round(limit_seconds * 1000))
    start_ms, end_ms, trimmed_at_limit = _validate_range(
        start_ms, end_ms, float(info["duration_seconds"]), limit_ms)
    requested_seconds = (end_ms - start_ms) / 1000.0
    # Leave one frame of headroom so the encoded file can never exceed the limit.
    encode_seconds = min(requested_seconds, max(MIN_CLIP_SECONDS, limit_seconds - ENCODE_SAFETY_SECONDS))
    _check_disk_space(folder, requested_seconds)

    source_width = int(info.get("display_width") or info.get("width") or 0)
    source_height = int(info.get("display_height") or info.get("height") or 0)
    if source_width < 2 or source_height < 2:
        raise ExportError("The recording has no usable video dimensions.")
    layout = framing.compute_layout(
        source_width, source_height, options.aspect, options.mode, options.crop_x, options.crop_y)

    destination = _unique_destination(folder, number)
    partial = folder / f".{destination.name}.partial.mp4"
    if on_started:
        on_started(str(destination))

    if cancelled.is_set():
        raise ExportCancelled("Export cancelled.")

    plan: reframe.ReframePlan | None = None
    framing_mode = "center"
    fallback_reason: str | None = "smart_reframe_disabled"
    reframe_ms = 0
    if options.smart_reframe and layout.mode == "crop":
        if on_stage:
            on_stage("reframing")
        try:
            plan = reframe.analyze_clip(
                source, info, start_ms, end_ms,
                settings=reframe.Settings.from_config(options.reels_config),
                cancelled=cancelled,
                crop_width=layout.crop.width / source_width,
                crop_height=layout.crop.height / source_height,
            )
            reframe_ms = int(round(plan.elapsed_seconds * 1000))
            framing_mode = "face" if plan.face_framing else "center"
            fallback_reason = plan.fallback_reason
        except reframe.ReframeUnavailable:
            plan = None
            framing_mode = "center"
            fallback_reason = "vision_unavailable"
        except InterruptedError:
            raise ExportCancelled("Export cancelled.")
        if cancelled.is_set():
            raise ExportCancelled("Export cancelled.")
    elif options.smart_reframe:
        fallback_reason = "not_applicable"
    else:
        fallback_reason = "disabled"

    with tempfile.TemporaryDirectory(prefix="bread-captions-") as temporary:
        temporary_path = Path(temporary)
        captions_filename = None
        cue_count = 0
        if options.captions:
            cues = captions.build_cues(transcript or [], start_ms, end_ms)
            cue_count = len(cues)
            if cues:
                ass_path = temporary_path / "captions.ass"
                captions.write_ass(
                    cues, layout.canvas_width, layout.canvas_height, ass_path,
                    options.caption_style,
                )
                captions_filename = ass_path.name
        crop_commands = None
        if plan is not None and layout.mode == "crop":
            script = temporary_path / "crop.txt"
            if reframe.write_sendcmd(
                plan, source_width, source_height,
                layout.crop.width, layout.crop.height, script,
            ):
                crop_commands = script.name
        graph = framing.build_filter_graph(layout, captions_filename, crop_commands)
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-accurate_seek", "-ss", f"{start_ms / 1000:.3f}", "-i", source,
            "-t", f"{encode_seconds:.3f}",
            "-filter_complex", graph,
            "-map", "[vout]", "-map", "0:a:0?", "-sn", "-dn",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(max(14, min(28, int(options.crf)))),
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-map_metadata", "-1", "-metadata:s:v:0", "rotate=0",
            "-progress", "pipe:1", "-nostats",
            "-f", "mp4", str(partial),
        ]
        process = subprocess.Popen(
            command,
            cwd=str(temporary_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        lines: queue.Queue[str | None] = queue.Queue()
        stderr_chunks: list[str] = []

        def read_stdout() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        def read_stderr() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                stderr_chunks.append(line)
                if len(stderr_chunks) > 120:
                    del stderr_chunks[:60]

        stdout_thread = threading.Thread(target=read_stdout, daemon=True)
        stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        try:
            on_progress(0.0)
            finalizing_sent = False
            furthest = 0.0
            while True:
                if cancelled.is_set():
                    raise ExportCancelled("Export cancelled.")
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    if process.poll() is not None:
                        break
                    continue
                if line is None:
                    break
                key, _, value = line.strip().partition("=")
                if key in ("out_time_us", "out_time_ms"):
                    try:
                        elapsed_us = int(value)
                    except ValueError:
                        continue
                    fraction = min(0.995, max(0.0, elapsed_us / (encode_seconds * 1_000_000)))
                    # FFmpeg progress output is not strictly monotonic around B-frame
                    # reordering; never let the UI move backwards.
                    if fraction > furthest:
                        furthest = fraction
                        on_progress(fraction)
                    if fraction >= 0.97 and not finalizing_sent and on_stage:
                        finalizing_sent = True
                        on_stage("finalizing")
            return_code = process.wait()
            stdout_thread.join(timeout=2)
            stderr_thread.join(timeout=2)
            stderr = "".join(stderr_chunks)
            if cancelled.is_set():
                raise ExportCancelled("Export cancelled.")
            if return_code != 0:
                raise ExportError(_friendly_failure(stderr))
            if not partial.is_file() or partial.stat().st_size == 0:
                raise ExportError("FFmpeg finished without writing a playable video file.")

            probe = _probe_output(partial)
            if not probe["has_audio"] and info.get("has_audio"):
                raise ExportError("The rendered clip lost its audio track.")
            duration = probe["duration"]
            if duration is not None and duration > limit_seconds + 0.02:
                raise ExportError(
                    f"The rendered clip is {duration:.2f} s, which exceeds the "
                    f"{limit_seconds:.0f} s Reel limit."
                )
            if requested_seconds > 2.0 and duration is not None and duration < requested_seconds - 1.0:
                raise ExportError(
                    "The rendered clip is shorter than the requested range; the source may end early."
                )
            if options.aspect != "original" and (
                probe["width"] != layout.canvas_width or probe["height"] != layout.canvas_height
            ):
                raise ExportError(
                    f"The rendered clip is {probe['width']}×{probe['height']} instead of "
                    f"{layout.canvas_width}×{layout.canvas_height}."
                )

            on_progress(1.0)
            if on_stage:
                on_stage("finalizing")
            try:
                partial.replace(destination)
            except OSError as exc:
                raise ExportError(f"The rendered clip could not be finalized: {exc}") from exc
            return RenderedClip(
                path=str(destination),
                duration_ms=int(round((duration or encode_seconds) * 1000)),
                width=probe["width"],
                height=probe["height"],
                framing_mode=framing_mode,
                framing_faces=plan.faces_detected if plan else 0,
                scene_cuts=plan.scene_cuts if plan else 0,
                captions_rendered=bool(captions_filename),
                caption_cues=cue_count,
                fallback_reason=fallback_reason,
                reframe_ms=reframe_ms,
                trimmed_at_limit=trimmed_at_limit,
            )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)
            stdout_thread.join(timeout=1)
            stderr_thread.join(timeout=1)
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            partial.unlink(missing_ok=True)
