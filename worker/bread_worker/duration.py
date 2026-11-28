"""Reel duration rules: every exported Reel stays at or below the hard maximum.

ClipsAI thinks in topic segments, and a topic can easily run for several
minutes. A Reel cannot: the exported file has to be 60 seconds or less. Taking
the first 60 seconds of a long topic cuts sentences in half and often throws
away the actual highlight, so this module selects the strongest *coherent*
window instead.

The selection is a pure function over transcript timestamps:

* windows are anchored on sentence boundaries, so a spoken sentence is never
  split in the middle,
* a window that starts and ends on complete sentences is preferred over one
  that clips the first or last sentence,
* speech coverage and word density break ties, so the chosen window is the
  densest talking, not merely the earliest,
* when the recording has no usable transcript the window is centred on the
  candidate's detected peak instead of blindly starting at its beginning.

The caller (``analysis.build_candidates``) rejects a candidate when no window
can be produced, and the renderer re-checks the limit with FFprobe.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_REEL_MS = 60_000
MIN_REEL_MS = 8_000
EDGE_PAD_MS = 120
SNAP_TOLERANCE_MS = 200


@dataclass(frozen=True)
class TrimResult:
    """A window that is guaranteed to satisfy ``0 < end - start <= max``."""

    start_ms: int
    end_ms: int
    trimmed: bool
    reason: str
    sentence_count: int
    speech_seconds: float

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def speech_coverage(self) -> float:
        duration = self.duration_ms / 1000.0
        return min(1.0, self.speech_seconds / duration) if duration > 0 else 0.0


def normalize_words(words: list | None) -> list[tuple[int, int]]:
    """Word intervals in milliseconds, sorted and de-duplicated.

    ``analysis`` already produces ``(start_ms, end_ms)`` tuples, while the
    transcript JSON uses dicts; both are accepted so tests and callers can pass
    whichever they have.
    """
    intervals: list[tuple[int, int]] = []
    for item in words or []:
        if isinstance(item, dict):
            try:
                start = float(item.get("start_seconds"))
                end = float(item.get("end_seconds"))
            except (TypeError, ValueError):
                continue
            start_ms, end_ms = int(round(start * 1000)), int(round(end * 1000))
        else:
            try:
                start_ms, end_ms = int(item[0]), int(item[1])
            except (TypeError, ValueError, IndexError):
                continue
        if end_ms > start_ms >= 0:
            intervals.append((start_ms, end_ms))
    intervals.sort()
    unique: list[tuple[int, int]] = []
    for interval in intervals:
        if unique and interval[0] <= unique[-1][0] and interval[1] <= unique[-1][1]:
            continue
        unique.append(interval)
    return unique


def normalize_sentences(sentences: list | None) -> list[dict]:
    normalized: list[dict] = []
    for sentence in sentences or []:
        try:
            start_ms = int(sentence["start_ms"])
            end_ms = int(sentence["end_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if end_ms <= start_ms:
            continue
        normalized.append({
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": str(sentence.get("text") or ""),
        })
    normalized.sort(key=lambda item: (item["start_ms"], item["end_ms"]))
    return normalized


def speech_seconds(words: list[tuple[int, int]], start_ms: int, end_ms: int) -> float:
    """Union of word intervals inside a window, so overlaps are counted once."""
    clipped = sorted(
        (max(start_ms, start), min(end_ms, end))
        for start, end in words
        if end > start_ms and start < end_ms
    )
    total = 0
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


def _snap_start(start_ms: int, words: list[tuple[int, int]]) -> int:
    best = None
    for word_start, _ in words:
        if abs(word_start - start_ms) <= SNAP_TOLERANCE_MS:
            if best is None or abs(word_start - start_ms) < abs(best - start_ms):
                best = word_start
    return start_ms if best is None else best


def _snap_end(end_ms: int, words: list[tuple[int, int]]) -> int:
    best = None
    for _, word_end in words:
        if abs(word_end - end_ms) <= SNAP_TOLERANCE_MS and word_end <= end_ms + SNAP_TOLERANCE_MS:
            if best is None or abs(word_end - end_ms) < abs(best - end_ms):
                best = word_end
    return end_ms if best is None else best


def _tighten(start_ms: int, end_ms: int, words: list[tuple[int, int]],
             sentences: list[dict], tolerance_ms: int = 300) -> tuple[int, int]:
    """Drop trailing/leading silence that a window picked up as padding.

    Windows are padded so speech does not start on the very first frame, but a
    window that ends two seconds after the last sentence is just dead air the
    Reel cannot afford. Edges are only moved when the silence is longer than the
    tolerance, so a short natural pause is preserved.
    """
    if sentences:
        inside = [s for s in sentences if s["end_ms"] > start_ms and s["start_ms"] < end_ms]
        if inside:
            if inside[0]["start_ms"] - start_ms > tolerance_ms:
                start_ms = inside[0]["start_ms"]
            if end_ms - inside[-1]["end_ms"] > tolerance_ms:
                end_ms = inside[-1]["end_ms"]
            return start_ms, end_ms
    if words:
        inside = [w for w in words if w[1] > start_ms and w[0] < end_ms]
        if inside:
            if inside[0][0] - start_ms > tolerance_ms:
                start_ms = inside[0][0]
            if end_ms - inside[-1][1] > tolerance_ms:
                end_ms = inside[-1][1]
    return start_ms, end_ms


def _window_score(start_ms: int, end_ms: int, words: list[tuple[int, int]],
                  sentences: list[dict], focus_ms: int, span_ms: int) -> float:
    length = end_ms - start_ms
    if length <= 0:
        return -1.0
    seconds = length / 1000.0
    coverage = min(1.0, speech_seconds(words, start_ms, end_ms) / seconds)
    overlapped = [s for s in sentences if s["end_ms"] > start_ms and s["start_ms"] < end_ms]
    complete = [s for s in sentences if s["start_ms"] >= start_ms - 1 and s["end_ms"] <= end_ms + 1]
    completeness = len(complete) / len(overlapped) if overlapped else 0.0
    word_count = sum(1 for start, end in words if end > start_ms and start < end_ms)
    density = min(1.0, word_count / max(1.0, seconds * 2.5))
    proximity = 1.0 - min(1.0, abs((start_ms + end_ms) / 2 - focus_ms) / max(1, span_ms))
    score = 0.50 * coverage + 0.25 * completeness + 0.15 * density + 0.10 * proximity
    if complete and str(complete[-1].get("text") or "").strip()[-1:] in ".!?":
        score += 0.03
    return score


def _sentence_windows(sentences: list[dict], max_ms: int, pad_ms: int,
                      duration_ms: int) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for index, sentence in enumerate(sentences):
        if sentence["start_ms"] >= duration_ms:
            break
        end_index = index
        # Greedily take whole sentences while the padded window still fits.
        while (end_index + 1 < len(sentences)
               and sentences[end_index]["end_ms"] - sentence["start_ms"] + 2 * pad_ms <= max_ms):
            end_index += 1
        start_ms = max(0, sentence["start_ms"] - pad_ms)
        end_ms = min(duration_ms, sentences[end_index]["end_ms"] + pad_ms)
        if end_ms - start_ms > max_ms:
            end_ms = start_ms + max_ms
        if end_ms > start_ms:
            windows.append((start_ms, end_ms))
    return windows


def _word_windows(words: list[tuple[int, int]], max_ms: int, pad_ms: int,
                  duration_ms: int) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    count = len(words)
    for index in range(count):
        start_ms = max(0, words[index][0] - pad_ms)
        if start_ms >= duration_ms:
            break
        end_index = index
        while (end_index + 1 < count
               and words[end_index][1] - start_ms + pad_ms <= max_ms):
            end_index += 1
        end_ms = min(duration_ms, words[end_index][1] + pad_ms)
        if end_ms - start_ms > max_ms:
            end_ms = start_ms + max_ms
        if end_ms > start_ms:
            windows.append((start_ms, end_ms))
    return windows


def trim_to_limit(start_ms: int, end_ms: int, max_ms: int,
                  words: list | None = None, sentences: list | None = None,
                  focus_ms: int | None = None,
                  min_ms: int = MIN_REEL_MS) -> TrimResult | None:
    """Fit ``start..end`` into ``max_ms`` keeping the strongest coherent part.

    Returns ``None`` only when the requested range itself is unusable.
    """
    start_ms = max(0, int(start_ms))
    end_ms = max(start_ms, int(end_ms))
    max_ms = int(max_ms)
    if max_ms <= 0 or end_ms <= start_ms:
        return None
    span_ms = end_ms - start_ms
    word_list = normalize_words(words)
    sentence_list = normalize_sentences(sentences)
    focus = start_ms + span_ms // 2 if focus_ms is None else max(start_ms, min(end_ms, int(focus_ms)))

    if span_ms <= max_ms:
        return TrimResult(
            start_ms=start_ms, end_ms=end_ms, trimmed=False, reason="",
            sentence_count=len([s for s in sentence_list if s["end_ms"] > start_ms and s["start_ms"] < end_ms]),
            speech_seconds=round(speech_seconds(word_list, start_ms, end_ms), 3),
        )

    windows = _sentence_windows(sentence_list, max_ms, EDGE_PAD_MS, end_ms)
    windows += _word_windows(word_list, max_ms, EDGE_PAD_MS, end_ms)
    # Last-resort anchor: a window centred on the detected peak.
    half = max_ms // 2
    windows.append((max(start_ms, focus - half), min(end_ms, focus + half)))

    best: tuple[float, int, int] | None = None
    for window_start, window_end in windows:
        window_start = max(start_ms, window_start)
        window_end = min(end_ms, window_end)
        if window_end - window_start > max_ms:
            continue
        if window_end - window_start <= 0:
            continue
        score = _window_score(window_start, window_end, word_list, sentence_list, focus, span_ms)
        if score < 0:
            continue
        key = (score, window_end - window_start)
        if best is None or key > (best[0], best[2] - best[1]):
            best = (score, window_start, window_end)

    if best is None:
        return None

    _, chosen_start, chosen_end = best
    chosen_start, chosen_end = _tighten(chosen_start, chosen_end, word_list, sentence_list)
    if word_list:
        snapped_start = _snap_start(chosen_start, word_list)
        snapped_end = _snap_end(chosen_end, word_list)
        if 0 < snapped_end - snapped_start <= max_ms:
            chosen_start, chosen_end = snapped_start, snapped_end
    # Absolute guarantee, regardless of padding or snapping.
    if chosen_end - chosen_start > max_ms:
        chosen_end = chosen_start + max_ms
    if chosen_end <= chosen_start:
        return None

    duration_ms = chosen_end - chosen_start
    target_min = min(min_ms, max_ms)
    if duration_ms < target_min:
        # A trim must never silently produce a shorter-than-minimum clip; grow
        # the window back toward the original candidate when the source allows,
        # without ever crossing the hard maximum.
        chosen_start = max(start_ms, chosen_end - target_min)
        chosen_end = min(end_ms, chosen_start + target_min, chosen_start + max_ms)
    sentences_inside = [s for s in sentence_list if s["start_ms"] >= chosen_start - 1 and s["end_ms"] <= chosen_end + 1]
    return TrimResult(
        start_ms=chosen_start,
        end_ms=chosen_end,
        trimmed=True,
        reason="max_duration",
        sentence_count=len(sentences_inside),
        speech_seconds=round(speech_seconds(word_list, chosen_start, chosen_end), 3),
    )


def max_reel_ms(config: dict | None = None) -> int:
    """Configured hard limit, clamped so configuration can never exceed 60 s."""
    options = (config or {}).get("reels") or {}
    try:
        value = int(options.get("max_duration_seconds", DEFAULT_MAX_REEL_MS // 1000))
    except (TypeError, ValueError):
        value = DEFAULT_MAX_REEL_MS // 1000
    return max(5_000, min(DEFAULT_MAX_REEL_MS, value * 1000))
