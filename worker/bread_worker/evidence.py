"""Build the evidence package for text-assisted and sampled-frame analysis.

Bread's deterministic pipeline already knows a lot: Whisper transcripts, audio
onsets, speech reactions and visual scene changes. A text-only model such as
Groq's GPT-OSS cannot see the recording, so it receives this evidence with
absolute timestamps and is asked to judge it. The prompt states that plainly.
"""

from __future__ import annotations

from typing import Any

from . import ai

#: How many transcript/event cues a single window may carry.
MAX_CUES = 24


def _segment_bounds(segment: dict[str, Any]) -> tuple[float, float] | None:
    start = segment.get("start_seconds", segment.get("startSeconds"))
    end = segment.get("end_seconds", segment.get("endSeconds"))
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return None
    return float(start), float(end)


def transcript_cues(transcript: list[dict[str, Any]], window: dict[str, Any],
                    padding_seconds: float = 3.0) -> list[dict[str, Any]]:
    """Transcript lines overlapping the window, with window-relative times."""
    start_ms = int(window["start_ms"])
    end_ms = int(window["end_ms"])
    start = start_ms / 1000.0 - padding_seconds
    end = end_ms / 1000.0 + padding_seconds
    cues: list[dict[str, Any]] = []
    for segment in transcript or []:
        bounds = _segment_bounds(segment)
        if not bounds:
            continue
        segment_start, segment_end = bounds
        if segment_end < start or segment_start > end:
            continue
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        cues.append({
            "at_seconds": round(segment_start - start_ms / 1000.0, 2),
            "abs_seconds": round(segment_start, 2),
            "text": text[:280],
        })
        if len(cues) >= MAX_CUES:
            break
    return cues


def build(window: dict[str, Any], transcript: list[dict[str, Any]],
          settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """The structured evidence package passed to a text or vision model."""
    start_ms = int(window["start_ms"])
    end_ms = int(window["end_ms"])
    signals = [str(signal) for signal in window.get("local_signals") or []]
    return {
        "window": {
            "start_seconds": round(start_ms / 1000.0, 2),
            "end_seconds": round(end_ms / 1000.0, 2),
            "duration_seconds": round(max(0.0, (end_ms - start_ms) / 1000.0), 2),
            "origin": window.get("origin", "candidate"),
            "local_score": int(window.get("local_score") or 0),
            "local_signals": signals,
            "local_description": window.get("local_description") or "",
        },
        "transcript": transcript_cues(transcript, window),
        "known_events": [
            {
                "signal": signal.replace("_", " "),
                "at_seconds": round(int(window.get("peak_ms") or start_ms) / 1000.0
                                    - start_ms / 1000.0, 2),
            }
            for signal in signals
        ],
        "analysis_options": {
            "max_windows": int((settings or {}).get("max_windows") or 0),
        },
    }


def render(evidence: dict[str, Any]) -> str:
    """A compact, deterministic text rendering of the evidence package."""
    window = evidence["window"]
    lines = [
        f"Window: {window['start_seconds']}s to {window['end_seconds']}s "
        f"({window['duration_seconds']}s long), from local window origin "
        f"'{window['origin']}'.",
        f"Local detector score: {window['local_score']}/100.",
        "Local signals: " + (", ".join(window["local_signals"]) or "none"),
    ]
    if window.get("local_description"):
        lines.append(f"Local visual/audio description: {window['local_description']}")
    if evidence.get("transcript"):
        lines.append("Transcript lines inside this window (seconds are from the window start):")
        for cue in evidence["transcript"]:
            lines.append(f"  [{cue['at_seconds']}s] {cue['text']}")
    else:
        lines.append("Transcript: no speech was transcribed inside this window.")
    if evidence.get("known_events"):
        lines.append("Detector events: " + ", ".join(
            f"{item['signal']} at {item['at_seconds']}s"
            for item in evidence["known_events"]))
    return "\n".join(lines)


def prompt(evidence: dict[str, Any],
           settings: dict[str, Any] | None = None) -> str:
    """Text-assisted analysis prompt: judge evidence, never claim to see frames."""
    return (
        "You are reviewing evidence about one short segment of a gaming recording. "
        "You cannot see or hear the recording; you only receive Bread's local "
        "transcript, detector signals and timestamps for this segment.\n\n"
        f"{ai.HIGHLIGHT_DEFINITION}\n\n"
        f"{render(evidence)}\n\n"
        "Rules:\n"
        "- Judge only the evidence above. Do not invent visuals, scores or dialogue.\n"
        "- peak_offset_seconds is the single most interesting instant measured in "
        "seconds from the start of this window (0 = window start).\n"
        "- If the evidence does not support a worthwhile moment, set is_highlight to "
        "false and interest_score below 25.\n"
        "- Set mostly_menu to true only when the transcript/evidence suggests menus, "
        "lobbies or loading screens.\n"
        "- reason is one short sentence grounded in the evidence above.\n"
        "\nReply with exactly one JSON object using these exact keys, and no other "
        "text. Numbers below are examples:\n"
        f"{ai.RESPONSE_TEMPLATE}\n"
        "\nPreferences for this recording:\n"
        f"{ai.preferences_block(settings)}"
    )
