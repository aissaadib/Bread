"""Candidate titles derived only from the transcript ClipsAI selected."""

from __future__ import annotations

import re

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def _clean(title: str) -> str:
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", title)
    title = re.sub(r"\s+", " ", title).strip(" .-_")
    return title[:72].rstrip(" .") or "Speech moment"


def _timestamp(peak_ms: int) -> str:
    seconds = max(0, int(peak_ms / 1000))
    return f"{seconds // 60:02d}-{seconds % 60:02d}"


def generate(candidate: dict, transcript: list[dict] | None = None) -> tuple[str, str]:
    """Return ``(title, title_source)`` using the candidate's own transcript text."""
    text = str(candidate.get("segment_text") or "").strip()
    if not text and transcript:
        start = candidate.get("start_ms", 0) / 1000
        end = candidate.get("end_ms", 0) / 1000
        text = " ".join(
            str(item.get("text") or "").strip()
            for item in transcript
            if float(item.get("end_seconds", 0)) >= start and float(item.get("start_seconds", 0)) <= end
        ).strip()
    first = _SENTENCE_BREAK.split(text, maxsplit=1)[0] if text else ""
    first = first.strip().strip("\"'“”")
    if len(first) > 64:
        first = first[:61].rstrip(" ,;:-") + "…"
    if first:
        return _clean(first), "transcript"
    return _clean(f"Speech moment {_timestamp(int(candidate.get('peak_ms') or 0))}"), "timestamp"
