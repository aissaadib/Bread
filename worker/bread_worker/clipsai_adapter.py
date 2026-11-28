"""Adapt Faster-Whisper output to ClipsAI's ``Transcription`` contract.

ClipsAI's ``ClipFinder`` reads a ``Transcription`` built from WhisperX
``char_info``. Bread builds the same structure from Faster-Whisper word
timestamps, so the upstream sentence/word/character derivation and the upstream
TextTiling engine run unchanged.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .clipsai.transcribe.transcription import Transcription


def build_char_info(segments: list[dict]) -> list[dict]:
    """Flatten word-timestamped segments into ClipsAI's per-character list."""
    chars: list[dict] = []
    for segment in segments:
        words = list(segment.get("words") or [])
        if not words:
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            words = [{
                "word": text,
                "start_seconds": float(segment.get("start_seconds") or 0.0),
                "end_seconds": float(segment.get("end_seconds") or 0.0),
            }]
        for word in words:
            token = str(word.get("word") or "").strip()
            if not token:
                continue
            start = float(word.get("start_seconds") or 0.0)
            end = float(word.get("end_seconds") or start)
            if chars:
                gap = float(chars[-1]["end_time"] if chars[-1]["end_time"] is not None else start)
                chars.append({"char": " ", "start_time": gap, "end_time": gap, "speaker": None})
            for character in token:
                chars.append({
                    "char": character,
                    "start_time": start,
                    "end_time": end,
                    "speaker": None,
                })
    return chars


def build_transcription(segments: list[dict], language: str | None = None) -> Transcription:
    """Create the transcription object the upstream ClipsAI engine consumes."""
    return Transcription({
        "source_software": "faster-whisper",
        "time_created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f"),
        "language": language or "unknown",
        "num_speakers": None,
        "char_info": build_char_info(segments),
    })
