"""Caption cue generation and ASS subtitle output.

Captions are built only from real Faster-Whisper words or segments. Nothing is
invented when transcription is unavailable.

The cues are short phrase-sized chunks (at most two lines, at most six words)
timed from word timestamps, so a caption appears when the phrase starts and
disappears when it ends. Overlaps are resolved explicitly: a cue never outlives
the next one.

Styling targets vertical social video: bold, high-contrast text in the
lower-middle safe area, above the app interface overlays at the bottom of
Reels/Shorts/TikTok.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MAX_WORDS = 6
MAX_LINE_CHARS = 22
MAX_CUE_SECONDS = 2.6
GAP_BREAK_SECONDS = 0.7
MIN_CUE_SECONDS = 0.30

#: Distance from the bottom edge, as a fraction of the canvas height. The
#: caption block sits above the platform UI (roughly the bottom 12–15%).
CAPTION_BAND_FRACTION = 0.20

STYLES = ("bold", "clean")


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    lines: tuple[str, ...]


def _split_lines(text: str) -> tuple[str, ...]:
    words = text.split()
    if not words:
        return ()
    if len(" ".join(words)) <= MAX_LINE_CHARS:
        return (" ".join(words),)
    best_index = 1
    best_delta = float("inf")
    for index in range(1, len(words)):
        left = len(" ".join(words[:index]))
        right = len(" ".join(words[index:]))
        delta = abs(left - right)
        if delta < best_delta:
            best_delta = delta
            best_index = index
    lines = (" ".join(words[:best_index]), " ".join(words[best_index:]))
    return lines


def _word_value(word: dict) -> str:
    value = str(word.get("word", "")).strip()
    return value


def _flush(words: list[dict], cues: list[Cue]) -> None:
    if not words:
        return
    text = " ".join(_word_value(word) for word in words).strip()
    if not text:
        words.clear()
        return
    lines = _split_lines(text)
    if lines:
        cues.append(Cue(float(words[0]["start_seconds"]), float(words[-1]["end_seconds"]), lines))
    words.clear()


def _resolve_overlaps(cues: list[Cue], limit: float) -> list[Cue]:
    """Never show two captions at once and never exceed the clip length."""
    ordered = sorted((cue for cue in cues if cue.lines and cue.end > cue.start), key=lambda cue: cue.start)
    resolved: list[Cue] = []
    for index, cue in enumerate(ordered):
        start = max(0.0, cue.start)
        if start >= limit:
            continue
        end = min(cue.end, limit)
        if index + 1 < len(ordered):
            end = min(end, max(start, ordered[index + 1].start))
        if end - start < MIN_CUE_SECONDS:
            continue
        resolved.append(Cue(start, end, cue.lines))
    return resolved


def build_cues(segments: list[dict], start_ms: int, end_ms: int) -> list[Cue]:
    clip_start = max(0, start_ms) / 1000.0
    clip_end = max(clip_start + 0.5, end_ms / 1000.0)
    clip_length = clip_end - clip_start
    cues: list[Cue] = []
    words: list[dict] = []

    for segment in segments or []:
        segment_words = segment.get("words") or []
        if segment_words:
            for raw_word in segment_words:
                try:
                    word = {
                        "word": _word_value(raw_word),
                        "start_seconds": float(raw_word["start_seconds"]),
                        "end_seconds": float(raw_word["end_seconds"]),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                if not word["word"]:
                    continue
                if words:
                    gap = word["start_seconds"] - float(words[-1]["end_seconds"])
                    current_span = word["end_seconds"] - float(words[0]["start_seconds"])
                    if gap > GAP_BREAK_SECONDS or len(words) >= MAX_WORDS or current_span > MAX_CUE_SECONDS:
                        _flush(words, cues)
                words.append(word)
                if word["word"][-1:] in ".!?":
                    _flush(words, cues)
        else:
            text = str(segment.get("text", "")).strip()
            if not text:
                continue
            try:
                segment_start = float(segment["start_seconds"])
                segment_end = float(segment["end_seconds"])
            except (KeyError, TypeError, ValueError):
                continue
            lines = _split_lines(text)
            if lines:
                cues.append(Cue(segment_start, segment_end, lines))
    _flush(words, cues)

    clipped: list[Cue] = []
    for cue in cues:
        if cue.end <= clip_start or cue.start >= clip_end:
            continue
        start = max(0.0, cue.start - clip_start)
        end = max(start + MIN_CUE_SECONDS, min(clip_end, cue.end) - clip_start)
        clipped.append(Cue(start, min(end, clip_length), cue.lines))
    return _resolve_overlaps(clipped, clip_length)


def _timestamp(seconds: float) -> str:
    total_centiseconds = max(0, int(round(seconds * 100)))
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{centiseconds:02d}"


def _style_line(style: str, canvas_width: int, canvas_height: int) -> str:
    if style not in STYLES:
        style = "bold"
    font_size = max(28, int(round(canvas_height * 0.042)))
    margin_v = max(40, int(round(canvas_height * CAPTION_BAND_FRACTION)))
    margin_h = max(40, int(round(canvas_width * 0.075)))
    if style == "clean":
        # Opaque box, regular weight: maximum contrast on busy gameplay.
        return (
            f"Style: Bread,Arial,{font_size},&H00FFFFFF,&H000000FF,&H00120F0A,&H99000000,"
            f"0,0,0,0,100,100,0,0,3,0,0,2,{margin_h},{margin_h},{margin_v},1"
        )
    return (
        f"Style: Bread,Arial,{font_size},&H00FFFFFF,&H000000FF,&H00120F0A,&H78000000,"
        f"1,0,0,0,100,100,0,0,1,3,1,2,{margin_h},{margin_h},{margin_v},1"
    )


def write_ass(cues: list[Cue], canvas_width: int, canvas_height: int, destination: Path,
              style: str = "bold") -> None:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {canvas_width}
PlayResY: {canvas_height}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{_style_line(style, canvas_width, canvas_height)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = [header]
    for cue in cues:
        if not cue.lines or cue.end <= cue.start:
            continue
        text = "\\N".join(
            line.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
            for line in cue.lines
        )
        lines.append(
            f"Dialogue: 0,{_timestamp(cue.start)},{_timestamp(cue.end)},Bread,,0,0,0,,{text}\n"
        )
    destination.write_text("".join(lines), encoding="utf-8")
