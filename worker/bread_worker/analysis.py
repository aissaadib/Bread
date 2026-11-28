"""ClipsAI candidate generation for Bread.

The candidate list is produced entirely by ClipsAI's ``ClipFinder``: sentence
embeddings, TextTiling topic boundaries, multi-round segmentation and its own
duration filters. This module only converts those clips into Bread's candidate
contract (millisecond boundaries, a deterministic segment score, evidence and a
transcript excerpt) and refines boundaries onto word timestamps.

There is no audio-peak, visual-difference or heuristic ranking here. Speech is
the only evidence ClipsAI claims, so it is the only evidence reported.
"""

from __future__ import annotations

import threading

from . import DEFAULT_CONFIG
from . import duration as duration_rules
from .clipsai.clip.clipfinder import ClipFinder
from .clipsai.transcribe.transcription import Transcription

ENGINE = "clipsai"
ENGINE_VERSION = "0.2.1"
MIN_CLIP_MS = 8_000
MAX_CLIP_MS = 120_000
SNAP_TOLERANCE_MS = 1_500


class TopicDetectionError(RuntimeError):
    code = "topic_detection_failed"


def settings(config: dict | None = None) -> dict:
    merged = dict((config or {}).get("clipsai") or {})
    defaults = DEFAULT_CONFIG.get("clipsai") or {}
    for key, value in defaults.items():
        merged.setdefault(key, value)
    return merged


def find_clips(transcription: Transcription, config: dict | None,
               embedder) -> list:
    """Run ClipsAI's ClipFinder with Bread's configured parameters."""
    options = settings(config)
    finder = ClipFinder(
        device=getattr(embedder, "device", None),
        min_clip_duration=int(options.get("min_clip_seconds", 15)),
        max_clip_duration=int(options.get("max_clip_seconds", 900)),
        cutoff_policy=str(options.get("cutoff_policy", "high")),
        embedding_aggregation_pool_method=str(
            options.get("embedding_aggregation_pool_method", "max")),
        smoothing_width=int(options.get("smoothing_width", 3)),
        window_compare_pool_method=str(options.get("window_compare_pool_method", "mean")),
        text_embedder=embedder,
    )
    return finder.find_clips(transcription)


def _word_intervals(transcription: Transcription) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for word in transcription.get_word_info():
        start = word.get("start_time")
        end = word.get("end_time")
        if start is None or end is None:
            continue
        start_ms = int(round(float(start) * 1000))
        end_ms = int(round(float(end) * 1000))
        if end_ms > start_ms:
            intervals.append((start_ms, end_ms))
    return intervals


def _snap(start_ms: int, end_ms: int, intervals: list[tuple[int, int]],
          tolerance_ms: int = SNAP_TOLERANCE_MS) -> tuple[int, int, bool]:
    """Move clip edges onto nearby word boundaries without jumping topics."""
    if not intervals:
        return start_ms, end_ms, False
    candidate_start = min(
        (start for start, _ in intervals if start_ms - tolerance_ms <= start <= start_ms + tolerance_ms),
        key=lambda value: abs(value - start_ms), default=None,
    )
    candidate_end = min(
        (end for _, end in intervals if end_ms - tolerance_ms <= end <= end_ms + tolerance_ms),
        key=lambda value: abs(value - end_ms), default=None,
    )
    moved = False
    if candidate_start is not None and candidate_start < end_ms:
        start_ms, moved = candidate_start, True
    if candidate_end is not None and candidate_end > start_ms:
        end_ms, moved = candidate_end, True
    return start_ms, end_ms, moved


def _speech_seconds(intervals: list[tuple[int, int]], start_ms: int, end_ms: int) -> float:
    """Union of word intervals inside the clip, so overlaps are not double counted."""
    clipped = sorted(
        (max(start_ms, start), min(end_ms, end)) for start, end in intervals
        if end > start_ms and start < end_ms
    )
    total = 0.0
    current_start = None
    current_end = None
    for start, end in clipped:
        if end <= start:
            continue
        if current_end is None or start > current_end:
            if current_start is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_start is not None:
        total += current_end - current_start
    return total / 1000.0


def _peak_ms(intervals: list[tuple[int, int]], start_ms: int, end_ms: int,
             window_ms: int = 4_000) -> int:
    """Center of the densest speech window, clamped inside the clip."""
    if end_ms <= start_ms:
        return start_ms
    window = min(window_ms, max(1_000, end_ms - start_ms))
    best_start = start_ms
    best_speech = -1.0
    position = start_ms
    while position + window <= end_ms:
        speech = _speech_seconds(intervals, position, position + window)
        if speech > best_speech:
            best_speech, best_start = speech, position
        position += max(500, window // 2)
    peak = best_start + window // 2
    return max(start_ms, min(end_ms, peak))


def _union_ms(spans: list[tuple[int, int]]) -> int:
    total = 0
    current_start = current_end = None
    for start, end in sorted(spans):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def _drop_merged_clips(clips: list) -> list:
    """Keep the finest topic segments ClipsAI found.

    ClipFinder's rounds add progressively coarser clips. A clip that contains
    at least two narrower clips which together cover most of its span is a merge
    of those topics, not a topic of its own, and is dropped in favour of them.
    """
    keep = []
    for clip in clips:
        start = int(round(float(clip.start_time) * 1000))
        end = int(round(float(clip.end_time) * 1000))
        span = end - start
        children = []
        for other in clips:
            if other is clip:
                continue
            other_start = int(round(float(other.start_time) * 1000))
            other_end = int(round(float(other.end_time) * 1000))
            if other_end <= other_start or other_end - other_start >= span * 0.9:
                continue
            if other_start >= start - 500 and other_end <= end + 500:
                children.append((other_start, other_end))
        if span > 0 and len(children) >= 2 and _union_ms(children) >= span * 0.7:
            continue
        keep.append(clip)
    return keep


def _sentence_info(transcription: Transcription) -> list[dict]:
    info = []
    for sentence in transcription.get_sentence_info():
        start = sentence.get("start_time")
        end = sentence.get("end_time")
        if start is None or end is None:
            continue
        info.append({
            "text": sentence["sentence"],
            "start_ms": int(round(float(start) * 1000)),
            "end_ms": int(round(float(end) * 1000)),
            "start_char": sentence.get("start_char"),
            "end_char": sentence.get("end_char"),
        })
    return info


def build_candidates(clips: list, transcription: Transcription, duration_ms: int,
                     config: dict | None = None,
                     cancelled: threading.Event | None = None) -> list[dict]:
    """Convert ClipsAI clips into Bread candidates."""
    options = settings(config)
    boundaries = (config or {}).get("boundaries") or {}
    minimum_ms = int(boundaries.get("min_clip_ms", MIN_CLIP_MS))
    # The Reel limit is hard: it caps whatever boundaries are configured, and
    # the renderer enforces it again before a file is written.
    maximum_ms = min(int(boundaries.get("max_clip_ms", MAX_CLIP_MS)),
                     duration_rules.max_reel_ms(config))
    max_candidates = max(1, int(options.get("max_candidates", 12)))
    minimum_coverage = float(options.get("min_speech_coverage", 0.1))
    language = transcription.language

    intervals = _word_intervals(transcription)
    sentences = _sentence_info(transcription)
    text = transcription.text or ""
    duration_ms = max(0, int(duration_ms)) or int(round(transcription.end_time * 1000))

    # ClipFinder deliberately adds the whole recording as a clip when it fits
    # under the maximum duration. That is a useful fallback for a short
    # recording, but it is not a topic segment: when ClipsAI also found real
    # segments, the placeholder must not outrank them.
    end_of_transcription = float(transcription.end_time)
    topic_clips = [
        clip for clip in clips
        if not (clip.start_time <= 0.001 and clip.end_time >= end_of_transcription - 0.5)
    ]
    if topic_clips:
        clips = topic_clips
    if len(clips) > 1:
        clips = _drop_merged_clips(clips)

    candidates: list[dict] = []
    for clip in clips:
        if cancelled is not None and cancelled.is_set():
            raise InterruptedError("Analysis cancelled.")
        start_ms = int(round(clip.start_time * 1000))
        end_ms = int(round(clip.end_time * 1000))
        start_ms, end_ms, snapped = _snap(start_ms, end_ms, intervals)
        start_ms = max(0, start_ms)
        end_ms = min(duration_ms or end_ms, end_ms)
        if end_ms - start_ms < minimum_ms:
            end_ms = min(duration_ms or start_ms + minimum_ms, start_ms + minimum_ms)
            start_ms = max(0, end_ms - minimum_ms)
        if end_ms <= start_ms:
            continue

        original_start_ms, original_end_ms = start_ms, end_ms
        trimmed = None
        if end_ms - start_ms > maximum_ms:
            # Select the strongest coherent window instead of truncating the
            # topic at an arbitrary timestamp.
            trimmed = duration_rules.trim_to_limit(
                start_ms, end_ms, maximum_ms, intervals, sentences,
                focus_ms=_peak_ms(intervals, start_ms, end_ms),
            )
            if trimmed is None:
                continue
            start_ms, end_ms = trimmed.start_ms, trimmed.end_ms
        if end_ms - start_ms < minimum_ms:
            continue

        speech = _speech_seconds(intervals, start_ms, end_ms)
        duration = (end_ms - start_ms) / 1000.0
        coverage = min(1.0, speech / duration) if duration > 0 else 0.0
        if coverage < minimum_coverage:
            continue

        inside = [sentence for sentence in sentences
                  if sentence["end_ms"] > start_ms and sentence["start_ms"] < end_ms]
        word_count = sum(1 for start, end in intervals if end > start_ms and start < end_ms)
        if trimmed is not None:
            # The excerpt must describe the window that was kept, not the whole
            # topic the window came from.
            excerpt = " ".join(sentence["text"] for sentence in inside).strip()
        else:
            excerpt = text[clip.start_char:clip.end_char].strip() if clip.start_char is not None else ""
        if not excerpt:
            excerpt = " ".join(sentence["text"] for sentence in inside).strip()

        score = min(100, int(round(45 + coverage * 40 + min(10, len(inside)))))
        explanation = (
            f"ClipsAI topic segment: {len(inside)} sentence"
            f"{'' if len(inside) == 1 else 's'}, {word_count} words, "
            f"{coverage * 100:.0f}% speech coverage."
        )
        if trimmed is not None:
            explanation += (
                f" Kept the strongest {duration:.1f} s window inside the "
                f"{maximum_ms / 1000:.0f} s Reel limit."
            )
        evidence = [{
            "signal": "clipsai_topic_segment",
            "timestamp_ms": sentence["start_ms"],
            "magnitude": round(coverage, 4),
            "metadata": {
                "sentence": sentence["text"][:200],
                "start_char": sentence["start_char"],
                "end_char": sentence["end_char"],
            },
        } for sentence in inside[:40]]

        candidates.append({
            "start_ms": start_ms,
            "peak_ms": _peak_ms(intervals, start_ms, end_ms),
            "end_ms": end_ms,
            "score": score,
            "signals": ["clipsai_topic_segment", "speech"],
            "evidence": evidence,
            "explanation": explanation,
            "origin": ENGINE,
            "engine": ENGINE,
            "engine_version": ENGINE_VERSION,
            "boundary_source": "clipsai",
            "boundary_snapped": snapped,
            "start_char": clip.start_char,
            "end_char": clip.end_char,
            "segment_text": excerpt[:2000],
            "sentence_count": len(inside),
            "word_count": word_count,
            "speech_coverage": round(coverage, 4),
            "speech_seconds": round(speech, 3),
            "language": language,
            "duration_trimmed": trimmed is not None,
            "original_start_ms": original_start_ms,
            "original_end_ms": original_end_ms,
        })

    # ClipsAI can return nested clips from several TextTiling rounds. Keep the
    # strongest non-overlapping set, then present them in timeline order.
    candidates.sort(key=lambda item: (-item["score"], item["start_ms"]))
    selected: list[dict] = []
    for candidate in candidates:
        if len(selected) >= max_candidates:
            break
        overlap = False
        for kept in selected:
            shared = min(candidate["end_ms"], kept["end_ms"]) - max(candidate["start_ms"], kept["start_ms"])
            if shared <= 0:
                continue
            shorter = min(candidate["end_ms"] - candidate["start_ms"],
                          kept["end_ms"] - kept["start_ms"])
            if shared / max(1, shorter) > 0.5:
                overlap = True
                break
        if not overlap:
            selected.append(candidate)
    selected.sort(key=lambda item: item["start_ms"])
    return selected


def segmentation_summary(transcription: Transcription, candidates: list[dict]) -> dict:
    """Describe the segmentation for storage and the transcript inspector."""
    sentences = _sentence_info(transcription)
    return {
        "engine": ENGINE,
        "engine_version": ENGINE_VERSION,
        "sentences": sentences,
        "sentence_count": len(sentences),
        "candidate_count": len(candidates),
        "text": transcription.text or "",
        "language": transcription.language,
    }
