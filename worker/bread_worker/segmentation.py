"""Transcript-driven segmentation derived from ClipsAI's TextTiling approach.

ClipsAI (MIT, https://github.com/ClipsAI/clipsai) identifies narrative clip
boundaries by comparing sentence embeddings on either side of a candidate
boundary, smoothing the resulting dissimilarity signal and cutting at depth
peaks. That idea is useful for spoken, narrative footage. Its implementation
needs PyTorch, sentence-transformers, WhisperX and Pyannote, which Bread must
not require for local gameplay analysis.

This module keeps the algorithm's shape — adjacent-window comparison, smoothing,
depth scoring, minimum/maximum segment length — and implements it with
deterministic lexical vectors. No model, no network, no new dependency.

It is one evidence source. A topic boundary is never, by itself, a gaming
highlight: narrative candidates are only produced in the explicit narrative
mode, and gaming ranking is untouched by this module.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

DEFAULT_MIN_SEGMENT_SECONDS = 12.0
DEFAULT_MAX_SEGMENT_SECONDS = 60.0
DEFAULT_WINDOW = 2
DEFAULT_SMOOTHING_WIDTH = 3
DEFAULT_MAX_SNAP_MS = 2500

_TOKEN = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    "a an the and or but if then than that this that's these those i you he she it we they me him her us them "
    "is are was were be been being am do does did doing have has had having of to in on at for with from by "
    "as about into over after before so just very really not no yes okay ok yeah um uh like well there here "
    "what which who whom whose when where why how all any both each few more most other some such only own same "
    "too can will would could should may might must shall our your their its my mine".split()
)


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall((text or "").lower())
            if token not in _STOPWORDS and len(token) > 1]


def _vector(text: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for token in tokenize(text):
        counts[token] = counts.get(token, 0.0) + 1.0
    norm = math.sqrt(sum(value * value for value in counts.values()))
    if norm:
        for token in counts:
            counts[token] /= norm
    return counts


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return max(0.0, min(1.0, sum(value * right.get(token, 0.0) for token, value in left.items())))


def _window_vector(vectors: list[dict[str, float]], start: int, end: int) -> dict[str, float]:
    combined: dict[str, float] = {}
    for index in range(max(0, start), min(len(vectors), end)):
        for token, value in vectors[index].items():
            combined[token] = combined.get(token, 0.0) + value
    norm = math.sqrt(sum(value * value for value in combined.values()))
    if norm:
        for token in combined:
            combined[token] /= norm
    return combined


def _smooth(values: list[float], width: int) -> list[float]:
    if width <= 1 or len(values) < 3:
        return list(values)
    half = width // 2
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - half)
        end = min(len(values), index + half + 1)
        window = values[start:end]
        smoothed.append(sum(window) / len(window))
    return smoothed


def boundary_scores(segments: list[dict], window: int = DEFAULT_WINDOW,
                    smoothing_width: int = DEFAULT_SMOOTHING_WIDTH) -> list[float]:
    """Return a depth score per inter-sentence gap.

    A high score means the sentences before the gap and after it talk about
    different things. Scores are computed with the same left/right window
    comparison ClipsAI uses, then smoothed to avoid one-word spikes.
    """
    if len(segments) < 3:
        return []
    vectors = [_vector(str(segment.get("text") or "")) for segment in segments]
    similarities: list[float] = []
    for index in range(1, len(segments)):
        left = _window_vector(vectors, index - window, index)
        right = _window_vector(vectors, index, index + window)
        similarities.append(_cosine(left, right))
    smoothed = _smooth(similarities, smoothing_width)

    # Depth score: how far a gap falls below the best (most similar) gaps on
    # either side of it within the window, as in TextTiling.
    scores: list[float] = []
    for index, value in enumerate(smoothed):
        left_peak = max(smoothed[max(0, index - window):index + 1])
        right_peak = max(smoothed[index:min(len(smoothed), index + window + 1)])
        scores.append(max(0.0, (left_peak - value) + (right_peak - value)))
    return scores


def _cutoff(scores: list[float], policy: str = "average") -> float:
    if not scores:
        return 0.0
    ordered = sorted(scores)
    if policy == "high":
        return ordered[int(len(ordered) * 0.85)]
    if policy == "low":
        return ordered[int(len(ordered) * 0.40)]
    mean = sum(scores) / len(scores)
    variance = sum((value - mean) ** 2 for value in scores) / len(scores)
    return mean + math.sqrt(variance) * 0.5


def find_boundaries(segments: list[dict], min_segment_seconds: float = DEFAULT_MIN_SEGMENT_SECONDS,
                    max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS,
                    window: int = DEFAULT_WINDOW) -> list[int]:
    """Choose sentence indices that start a new segment.

    Boundaries are selected strongest-first so that minimum and maximum segment
    durations are respected deterministically, rather than in transcript order.
    """
    scores = boundary_scores(segments, window)
    if not scores:
        return []
    threshold = _cutoff(scores)
    candidates = [(scores[index - 1], index) for index in range(1, len(segments))
                  if scores[index - 1] > 0 and scores[index - 1] >= threshold]
    candidates.sort(key=lambda item: (-item[0], item[1]))
    starts = [0]
    for _, index in candidates:
        if index <= 0 or index >= len(segments):
            continue
        previous = segments[starts[-1]]
        current = segments[index]
        if float(current["start_seconds"]) - float(previous["start_seconds"]) < min_segment_seconds:
            continue
        if float(current["start_seconds"]) - float(previous["start_seconds"]) > max_segment_seconds:
            continue
        if starts[-1] == index:
            continue
        starts.append(index)
    return sorted(starts[1:])


def _segment_text(segments: Iterable[dict]) -> str:
    return " ".join(str(segment.get("text") or "").strip() for segment in segments).strip()


def narrative_segments(transcript: list[dict], duration_seconds: float,
                       min_segment_seconds: float = DEFAULT_MIN_SEGMENT_SECONDS,
                       max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS) -> list[dict]:
    """Split a transcript into coherent narrative segments.

    Returns an empty list when the transcript is too short or too sparse to
    support a topic comparison; the caller reports that state instead of
    inventing segments.
    """
    usable = [segment for segment in transcript
              if float(segment.get("end_seconds", 0)) > float(segment.get("start_seconds", 0))
              and str(segment.get("text") or "").strip()]
    if len(usable) < 6 or duration_seconds <= 0:
        return []
    boundaries = find_boundaries(usable, min_segment_seconds, max_segment_seconds)
    if not boundaries:
        # Uniform speech has no topic shift. Reporting the whole video as one
        # "narrative segment" would be an invented cut, so report nothing.
        return []
    starts = [0, *boundaries, len(usable)]
    scores = boundary_scores(usable)
    segments: list[dict] = []
    for position in range(len(starts) - 1):
        first, last = starts[position], starts[position + 1]
        chunk = usable[first:last]
        if not chunk:
            continue
        start_seconds = max(0.0, float(chunk[0]["start_seconds"]))
        end_seconds = min(float(duration_seconds), float(chunk[-1]["end_seconds"]))
        if end_seconds - start_seconds < min_segment_seconds * 0.5:
            continue
        boundary_strength = float(scores[first - 1]) if first > 0 and first - 1 < len(scores) else 0.0
        segments.append({
            "start_ms": int(round(start_seconds * 1000)),
            "end_ms": int(round(end_seconds * 1000)),
            "text": _segment_text(chunk)[:400],
            "sentence_count": len(chunk),
            "boundary_strength": round(boundary_strength, 4),
        })
    return segments


def snap_candidate(candidate: dict, transcript: list[dict],
                   max_shift_ms: int = DEFAULT_MAX_SNAP_MS) -> dict:
    """Move clip boundaries onto nearby sentence boundaries.

    This only adjusts timing; it never changes the candidate's score, signals or
    evidence, so gaming detection stays exactly as observed. Shifts are capped
    and the peak always stays inside the clip.
    """
    if not transcript or max_shift_ms <= 0:
        return candidate
    start_ms = int(candidate["start_ms"])
    end_ms = int(candidate["end_ms"])
    peak_ms = int(candidate["peak_ms"])
    best_start: int | None = None
    best_end: int | None = None
    for segment in transcript:
        sentence_start = int(round(float(segment["start_seconds"]) * 1000))
        sentence_end = int(round(float(segment["end_seconds"]) * 1000))
        if sentence_end <= sentence_start:
            continue
        if start_ms - max_shift_ms <= sentence_start <= start_ms:
            if best_start is None or sentence_start > best_start:
                best_start = sentence_start
        if end_ms <= sentence_end <= end_ms + max_shift_ms:
            if best_end is None or sentence_end < best_end:
                best_end = sentence_end
    adjusted = dict(candidate)
    changed = False
    if best_start is not None and best_start < peak_ms and best_start != start_ms:
        adjusted["start_ms"] = best_start
        changed = True
    if best_end is not None and best_end > adjusted["peak_ms"] and best_end != end_ms:
        adjusted["end_ms"] = best_end
        changed = True
    if changed:
        adjusted["boundary_source"] = "transcript"
    return adjusted
