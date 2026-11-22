"""Optional cloud AI assessment layer (network-free core).

This module holds everything about Gemini assessment that can be tested without
a network connection: window planning over the local detector's candidates,
prompt construction, strict validation of the returned JSON, and fusion of the
semantic score with the existing local evidence.

The HTTP transport lives in ``gemini.py`` and orchestration in ``ai_worker.py``.
Bread stays fully functional when this layer never runs.
"""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MODEL = "gemini-3.8-flash"

EVENT_TYPES = (
    "goal",
    "point",
    "round_win",
    "clutch",
    "skilled_play",
    "unexpected_death",
    "funny_moment",
    "reaction",
    "chase",
    "fail",
    "other",
    "none",
)

EVENT_LABELS = {
    "goal": "Goal",
    "point": "Point scored",
    "round_win": "Round win",
    "clutch": "Clutch play",
    "skilled_play": "Skilled play",
    "unexpected_death": "Unexpected death",
    "funny_moment": "Funny moment",
    "reaction": "Reaction",
    "chase": "Chase",
    "fail": "Failed attempt",
    "other": "Highlight",
    "none": "No highlight",
}

#: Model output is constrained to this schema so a malformed reply is a
#: protocol error we can reject instead of guessing at free-form text.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "is_highlight": {"type": "BOOLEAN"},
        "event_type": {"type": "STRING", "enum": list(EVENT_TYPES)},
        "category": {"type": "STRING"},
        "interest_score": {"type": "INTEGER"},
        "confidence": {"type": "NUMBER", "nullable": True},
        "peak_offset_seconds": {"type": "NUMBER", "nullable": True},
        "start_offset_seconds": {"type": "NUMBER", "nullable": True},
        "end_offset_seconds": {"type": "NUMBER", "nullable": True},
        "reason": {"type": "STRING"},
        "visually_clear": {"type": "BOOLEAN"},
        "mostly_menu": {"type": "BOOLEAN"},
        "visual_focus": {
            "type": "OBJECT",
            "nullable": True,
            "properties": {"x": {"type": "NUMBER"}, "y": {"type": "NUMBER"}},
            "required": ["x", "y"],
        },
    },
    "required": ["is_highlight", "event_type", "interest_score", "reason"],
}

#: A literal reply template. Small local models follow an example far more
#: reliably than a prose schema description, and the keys must be exact or the
#: reply is rejected.
RESPONSE_TEMPLATE = (
    '{"is_highlight": true, "event_type": "goal", "interest_score": 82, '
    '"confidence": 0.82, "peak_offset_seconds": 8.5, '
    '"start_offset_seconds": 5.0, "end_offset_seconds": 12.0, '
    '"mostly_menu": false, "reason": "One sentence about what happens."}'
)

HIGHLIGHT_DEFINITION = (
    "A worthwhile gaming highlight is one self-contained moment where the outcome "
    "of play visibly changes or a human reaction peaks: a goal, a point or round win, "
    "a clutch or comeback, a skilled play such as a double kill or ace, an unexpected "
    "death or failure, a funny glitch, a jump-scare, or a decisive fight. "
    "It is NOT: a menu, loading screen, lobby, inventory or settings screen, "
    "ordinary traversal with no consequence, a scoreboard with no action, "
    "or a static view with only ambient noise."
)

DEFAULTS: dict[str, Any] = {
    "model": DEFAULT_MODEL,
    "max_windows": 6,
    "frames_per_window": 3,
    "window_seconds": 22,
    "segment_seconds": 30,
    "pre_roll_seconds": 4,
    "post_roll_seconds": 6,
    "sample_every_seconds": 300,
    "max_sample_windows": 2,
    "low_confidence_score": 45,
    "max_low_confidence_windows": 2,
    "segment_max_width": 720,
    "request_timeout_seconds": 150,
    "max_retries": 3,
    "local_weight": 0.6,
    "ai_weight": 0.4,
    # Detection preferences. They shape the prompt and the validation bounds;
    # they never relax the checks themselves.
    "max_clips": 5,
    "min_clip_seconds": 3.0,
    "max_clip_seconds": 30.0,
    "sensitivity": 1,
    "game_category": "",
    "include_events": [],
    "exclude_events": [],
    "custom_instructions": "",
    #: How many times one window's reply may be retried after failing validation.
    "response_attempts": 2,
}

#: A valid category token for the include/exclude filters.
def valid_event_token(value: str) -> bool:
    return value in EVENT_TYPES


class AssessmentError(ValueError):
    """The model reply could not be trusted as a valid assessment."""

    def __init__(self, message: str, code: str = "invalid_response"):
        super().__init__(message)
        self.code = code


def settings(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge the stored ``ai`` config over the defaults, ignoring bad values.

    Accepts either a full analysis config (``{"ai": {...}}``) or an already
    flattened options dict, so callers cannot silently fall back to the
    defaults and ignore the user's window budget.
    """
    merged = dict(DEFAULTS)
    raw: dict[str, Any] | None = None
    if isinstance(config, dict):
        nested = config.get("ai")
        if isinstance(nested, dict):
            raw = nested
        elif any(key in config for key in DEFAULTS):
            raw = config
    if isinstance(raw, dict):
        for key, value in raw.items():
            if key not in merged:
                continue
            default = merged[key]
            if isinstance(default, bool):
                merged[key] = bool(value)
            elif isinstance(default, int) and not isinstance(default, bool):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    merged[key] = int(value)
            elif isinstance(default, float):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    merged[key] = float(value)
            elif isinstance(value, str):
                merged[key] = value
            elif isinstance(default, list) and isinstance(value, (list, tuple, str)):
                merged[key] = value
    merged["max_windows"] = max(1, min(12, int(merged["max_windows"])))
    merged["frames_per_window"] = max(1, min(8, int(merged["frames_per_window"])))
    merged["window_seconds"] = max(6.0, min(60.0, float(merged["window_seconds"])))
    merged["segment_seconds"] = max(
        merged["window_seconds"], min(120.0, float(merged["segment_seconds"]))
    )
    merged["max_retries"] = max(0, min(6, int(merged["max_retries"])))
    merged["response_attempts"] = max(1, min(3, int(merged["response_attempts"])))
    merged["max_clips"] = max(1, min(20, int(merged["max_clips"])))
    merged["min_clip_seconds"] = max(1.0, min(60.0, float(merged["min_clip_seconds"])))
    merged["max_clip_seconds"] = max(
        merged["min_clip_seconds"], min(120.0, float(merged["max_clip_seconds"]))
    )
    merged["sensitivity"] = max(0, min(2, int(merged["sensitivity"])))
    merged["game_category"] = str(merged.get("game_category") or "").strip()[:80]
    merged["custom_instructions"] = str(
        merged.get("custom_instructions") or ""
    ).strip()[:400]
    for key in ("include_events", "exclude_events"):
        merged[key] = _event_list(merged.get(key))
    return merged


def _event_list(value: Any) -> list[str]:
    """Normalize a category filter to known event tokens, order preserved."""
    if isinstance(value, str):
        items = [part for part in value.replace(";", ",").split(",")]
    elif isinstance(value, (list, tuple)):
        items = [str(part) for part in value]
    else:
        return []
    cleaned: list[str] = []
    for item in items:
        token = item.strip().lower()
        if token and valid_event_token(token) and token not in cleaned and token != "none":
            cleaned.append(token)
    return cleaned


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


def _pick(item: dict[str, Any], snake: str, camel: str, default: Any = None) -> Any:
    """The Rust host writes camelCase; the local pipeline uses snake_case."""
    if snake in item and item[snake] is not None:
        return item[snake]
    if camel in item and item[camel] is not None:
        return item[camel]
    return default


def normalize_candidates(candidates: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in candidates or []:
        if not isinstance(item, dict):
            continue
        normalized.append({
            "id": _pick(item, "id", "id"),
            "start_ms": int(_pick(item, "start_ms", "startMs", 0) or 0),
            "peak_ms": int(_pick(item, "peak_ms", "peakMs", 0) or 0),
            "end_ms": int(_pick(item, "end_ms", "endMs", 0) or 0),
            "score": int(_pick(item, "score", "score", 0) or 0),
            "signals": list(_pick(item, "signals", "signals", []) or []),
        })
    return normalized


def plan_windows(
    candidates: list[dict[str, Any]],
    duration_ms: int,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Choose a bounded set of segments to send to the model.

    Every locally detected candidate gets priority, so Gemini sees the same
    evidence the user sees. Promising low-confidence candidates and periodic
    samples are included afterwards so the model can also surface moments the
    local detector missed, which is the whole point of adding it.
    """
    options = settings(config)
    duration_ms = max(1, int(duration_ms))
    window_ms = int(options["window_seconds"] * 1000)
    segment_ms = int(options["segment_seconds"] * 1000)
    pre_roll_ms = int(options["pre_roll_seconds"] * 1000)
    post_roll_ms = int(options["post_roll_seconds"] * 1000)

    def make_window(peak_ms: int, candidate: dict[str, Any] | None,
                    origin: str) -> dict[str, Any]:
        peak_ms = int(_clamp(peak_ms, 0, max(0, duration_ms - 1)))
        start = peak_ms - pre_roll_ms - (window_ms - pre_roll_ms - post_roll_ms) // 2
        start = int(_clamp(start, 0, max(0, duration_ms - 1000)))
        end = int(min(duration_ms, start + window_ms))
        if end - start > segment_ms:
            end = start + segment_ms
        if end <= start:
            end = min(duration_ms, start + 1000)
        return {
            "start_ms": start,
            "end_ms": end,
            "origin": origin,
            "candidate_id": int(candidate["id"]) if candidate and candidate.get("id") is not None else None,
            "local_score": int(candidate.get("score", 0)) if candidate else 0,
            "local_signals": list(candidate.get("signals") or []) if candidate else [],
            "peak_ms": peak_ms,
        }

    ordered = sorted(
        normalize_candidates(candidates),
        key=lambda item: (-float(item.get("score", 0)), int(item.get("start_ms", 0))),
    )
    windows: list[dict[str, Any]] = []
    low_confidence_limit = int(options["max_low_confidence_windows"])
    low_confidence_used = 0
    low_threshold = int(options["low_confidence_score"])

    for candidate in ordered:
        if len(windows) >= int(options["max_windows"]):
            break
        score = float(candidate.get("score", 0))
        if score < low_threshold:
            if low_confidence_used >= low_confidence_limit:
                continue
            low_confidence_used += 1
        peak = int(candidate.get("peak_ms") or candidate.get("start_ms") or 0)
        window = make_window(peak, candidate, "candidate")
        if any(_overlaps(window, existing) for existing in windows):
            continue
        windows.append(window)

    sample_limit = int(options["max_sample_windows"])
    sample_every_ms = max(30_000, int(options["sample_every_seconds"] * 1000))
    sampled = 0
    position = sample_every_ms // 2
    while (
        sampled < sample_limit
        and len(windows) < int(options["max_windows"])
        and position < duration_ms
    ):
        window = make_window(position, None, "sample")
        if not any(_overlaps(window, existing) for existing in windows):
            windows.append(window)
            sampled += 1
        position += sample_every_ms

    for index, window in enumerate(windows):
        window["index"] = index
    return windows


def _overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
    start = max(int(left["start_ms"]), int(right["start_ms"]))
    end = min(int(left["end_ms"]), int(right["end_ms"]))
    if end <= start:
        return False
    shorter = min(
        int(left["end_ms"]) - int(left["start_ms"]),
        int(right["end_ms"]) - int(right["start_ms"]),
    )
    return (end - start) >= shorter * 0.5


def preferences_block(options: dict[str, Any] | None = None) -> str:
    """The user's detection preferences, rendered for the prompt.

    Every line is a constraint on the *judgement*. Nothing here can make Bread
    accept an unvalidated timestamp.
    """
    config = settings(options)
    lines: list[str] = []
    if config["game_category"]:
        lines.append(
            f"Game or genre: {config['game_category']}. Judge events in that context."
        )
    if config["include_events"]:
        wanted = ", ".join(EVENT_LABELS.get(token, token)
                           for token in config["include_events"])
        lines.append(f"Only these event types are wanted: {wanted}.")
    if config["exclude_events"]:
        unwanted = ", ".join(EVENT_LABELS.get(token, token)
                             for token in config["exclude_events"])
        lines.append(f"Never return these event types: {unwanted}.")
    sensitivity = int(config["sensitivity"])
    if sensitivity == 0:
        lines.append(
            "Sensitivity: strict. Only return a highlight when the outcome clearly "
            "changes; leave ambiguous moments out."
        )
    elif sensitivity == 2:
        lines.append(
            "Sensitivity: eager. Include smaller but still deliberate moments; never "
            "include ordinary traversal, menus or loading."
        )
    else:
        lines.append("Sensitivity: balanced.")
    lines.append(
        f"A clip should be {round(float(config['min_clip_seconds']))} to "
        f"{round(float(config['max_clip_seconds']))} seconds of the recording."
    )
    lines.append(
        f"Return at most {int(config['max_clips'])} highlight(s); fewer, or none, is "
        "a valid answer."
    )
    if config["custom_instructions"]:
        lines.append(f"Additional instructions: {config['custom_instructions']}")
    return "".join(f"- {line}\n" for line in lines)


def build_prompt(window: dict[str, Any],
                 options: dict[str, Any] | None = None) -> str:
    """Explicit instructions; deliberately not "find viral moments"."""
    local_note = ""
    if window.get("origin") == "candidate" and window.get("local_signals"):
        signals = ", ".join(str(signal).replace("_", " ") for signal in window["local_signals"])
        local_note = (
            f"\n\nContext: a local signal detector flagged this window "
            f"({signals}). Treat that as a hint only, not as proof." 
        )
    return (
        "You are reviewing one short segment cut from a gaming recording. "
        "Judge only what is visible or audible inside this segment.\n\n"
        f"{HIGHLIGHT_DEFINITION}\n\n"
        "Rules:\n"
        "- peak_offset_seconds is the single most interesting instant, measured in "
        "seconds from the start of this segment (0 = first frame).\n"
        "- start_offset_seconds and end_offset_seconds bracket the clip to share and "
        "must satisfy start <= peak <= end inside this segment.\n"
        "- If nothing worthwhile happens, set is_highlight to false, interest_score "
        "below 25, and peak_offset_seconds to null.\n"
        "- Set mostly_menu to true when the segment is menus, lobbies, loading "
        "screens, inventories or scoreboards rather than gameplay.\n"
        "- visual_focus is the normalized centre of the primary action "
        "(x and y between 0 and 1) when a single focus exists.\n"
        "- reason is one sentence about what actually happens, with no speculation "
        "about anything outside this segment.\n"
        "- Output JSON that matches the provided schema.\n"
        "\nReply with exactly one JSON object using these exact keys, and no other "
        "text. Numbers below are examples:\n"
        f"{RESPONSE_TEMPLATE}\n"
        "\nPreferences for this recording:\n"
        f"{preferences_block(options)}"
        f"{local_note}"
    )


def build_frame_prompt(window: dict[str, Any], frames: list[dict[str, Any]],
                       transcript_cues: list[dict[str, Any]] | None = None,
                       options: dict[str, Any] | None = None) -> str:
    """Prompt for sampled-frame analysis: a few stills, not continuous video."""
    start_ms = int(window["start_ms"])
    times = ", ".join(
        f"{round((int(frame['timestampMs']) - start_ms) / 1000.0, 2)}s "
        f"(recording {round(int(frame['timestampMs']) / 1000.0, 2)}s)"
        for frame in frames
    )
    cues = ""
    if transcript_cues:
        lines = [f"  [{cue['at_seconds']}s] {cue['text']}" for cue in transcript_cues[:12]]
        cues = "\nTranscript lines inside this window:\n" + "\n".join(lines) + "\n"
    elif transcript_cues is not None:
        cues = "\nNo speech was transcribed inside this window.\n"
    signals = ", ".join(str(signal).replace("_", " ")
                        for signal in window.get("local_signals") or [])
    return (
        "You are reviewing a few still frames sampled from one short segment of a "
        "gaming recording. The frames are not continuous video and you cannot hear "
        "audio, so judge only what is visible plus the text evidence below.\n\n"
        f"{HIGHLIGHT_DEFINITION}\n\n"
        f"The window runs {round((int(window['end_ms']) - start_ms) / 1000.0, 2)}s, "
        f"starting at {round(start_ms / 1000.0, 2)}s in the recording. "
        f"The attached images are at: {times} (in the order attached).\n"
        + (f"Local detector signals: {signals}.\n" if signals else "")
        + cues
        + "\nPreferences for this recording:\n"
        + preferences_block(options)
        + "\nRules:\n"
        "- peak_offset_seconds is the most interesting instant, in seconds from the "
        "start of this window (0 = window start).\n"
        "- start_offset_seconds and end_offset_seconds bracket the clip you would "
        "share. They must satisfy start <= peak <= end and stay inside this window.\n"
        "- The frames are stills, so place the peak on the frame closest to the "
        "event and widen the clip to cover what leads into it and what follows.\n"
        "- If the frames show menus, lobbies, loading screens or inventories, set "
        "mostly_menu to true.\n"
        "- If nothing worthwhile is visible, set is_highlight to false and "
        "interest_score below 25 with peak_offset_seconds null.\n"
        "- visual_focus is the normalized centre of the main action (0 to 1) if a "
        "single focus is visible.\n"
        "- reason is one sentence about what is visible in the frames, with no "
        "speculation beyond them.\n"
        "\nReply with exactly one JSON object using these exact keys, and no other "
        "text and no duplicate keys. Numbers below are examples:\n"
        f"{RESPONSE_TEMPLATE}\n"
        "- event_type must be one of: "
        + ", ".join(EVENT_TYPES)
        + ".\n- interest_score is 0-100; confidence is 0.0-1.0."
    )


def build_reasoning_prompt(window: dict[str, Any], visual_note: str,
                           evidence_text: str,
                           options: dict[str, Any] | None = None) -> str:
    """Second pass: a text model reasons over the vision model's observation."""
    return (
        "You are the final judge for one short segment of a gaming recording. Another "
        "model looked at a few sampled still frames and reported the observation "
        "below. You cannot see the recording; use that observation, the transcript "
        "and the detector evidence together.\n\n"
        f"{HIGHLIGHT_DEFINITION}\n\n"
        f"Visual observation from the frame model:\n{visual_note.strip()[:1200]}\n\n"
        f"{evidence_text}\n\n"
        "Rules:\n"
        "- Combine the visual observation with the transcript evidence; neither alone "
        "is proof.\n"
        "- peak_offset_seconds is in seconds from the start of this window.\n"
        "- If the moment is not worth sharing, set is_highlight false and "
        "interest_score below 25.\n"
        "- reason is one grounded sentence and must not invent details that are not "
        "in the observation or the evidence.\n"
        "\nReply with exactly one JSON object using these exact keys, and no other "
        "text. Numbers below are examples:\n"
        f"{RESPONSE_TEMPLATE}\n"
        "\nPreferences for this recording:\n"
        f"{preferences_block(options)}"
    )


def normalized_result(assessment: dict[str, Any], window: dict[str, Any], *,
                      provider: str, model: str, input_mode: str,
                      models: list[str] | None = None) -> dict[str, Any]:
    """The shared result schema every provider is normalized into."""
    return {
        "candidateId": window.get("candidate_id"),
        "windowStartMs": int(window["start_ms"]),
        "windowEndMs": int(window["end_ms"]),
        "origin": window.get("origin", "candidate"),
        "isHighlight": assessment["is_highlight"],
        "eventType": assessment["event_type"],
        "category": assessment.get("category", assessment["event_type"]),
        "interestScore": assessment["interest_score"],
        "confidence": assessment.get("confidence", assessment["interest_score"]),
        "peakMs": assessment["peak_ms"],
        "clipStartMs": (assessment.get("clip_start_ms") if assessment.get("clip_start_ms") is not None
                        else int(window["start_ms"])),
        "clipEndMs": (assessment.get("clip_end_ms") if assessment.get("clip_end_ms") is not None
                      else int(window["end_ms"])),
        "provenance": "ai",
        "peakOffsetSeconds": (None if assessment["peak_ms"] is None else
                              round((assessment["peak_ms"] - int(window["start_ms"]))
                                    / 1000.0, 2)),
        "reason": assessment["reason"],
        "visualFocus": (None if assessment["focus_x"] is None else {
            "x": assessment["focus_x"], "y": assessment["focus_y"]}),
        "aiTitle": build_title(assessment),
        "focusX": assessment["focus_x"],
        "focusY": assessment["focus_y"],
        "mostlyMenu": assessment["mostly_menu"],
        "provider": provider,
        "model": model,
        "inputMode": input_mode,
        "models": list(models or [model]),
        "assessedAt": _now_iso(),
    }


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


def _number(value: Any) -> float | None:
    """A finite number, or None. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    as_float = float(value)
    if as_float != as_float or as_float in (float("inf"), float("-inf")):
        return None
    return as_float


def _offset_ms(payload: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _number(payload.get(key))
        if value is not None:
            return value
    return None


def parse_assessment(
    payload: Any, window: dict[str, Any], *, duration_ms: int | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a model reply and convert it to absolute timestamps.

    The model only ever returns *window-relative* offsets. Absolute times are
    computed here, from the window Bread created, so a hallucinated or copied
    timestamp cannot escape validation. Every failure mode raises
    ``AssessmentError`` so the caller records the rejection instead of inventing
    evidence.
    """
    if isinstance(payload, str):
        text = _strip_fences(payload)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AssessmentError(f"The model reply was not valid JSON: {exc.msg}",
                                  "invalid_json") from exc
    if not isinstance(payload, dict):
        raise AssessmentError("The model reply was not a JSON object.", "invalid_shape")

    is_highlight = payload.get("is_highlight")
    if not isinstance(is_highlight, bool):
        raise AssessmentError("The model reply is missing a boolean is_highlight.",
                              "missing_is_highlight")

    raw_score = payload.get("interest_score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        # ``confidence`` is a documented field of the same schema; when the model
        # supplies only that, it is the same 0-100 judgement.
        fallback = payload.get("confidence")
        if not isinstance(fallback, bool) and isinstance(fallback, (int, float)):
            raw_score = (float(fallback) * 100.0 if float(fallback) <= 1.0
                         else float(fallback))
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise AssessmentError("The model reply has no numeric interest_score.",
                              "missing_interest_score")
    interest = int(round(_clamp(float(raw_score), 0.0, 100.0)))

    event_type = payload.get("event_type")
    if not isinstance(event_type, str) or not event_type.strip():
        # The category is descriptive, so an absent one becomes the documented
        # "other" bucket instead of inventing a type or discarding a valid
        # timestamp judgement.
        event_type = "other"
    else:
        event_type = event_type.strip().lower()
        if event_type not in EVENT_TYPES:
            event_type = "other"

    reason = payload.get("reason")
    reason = reason.strip()[:400] if isinstance(reason, str) else ""

    start_ms = int(window["start_ms"])
    end_ms = int(window["end_ms"])
    duration_seconds = max(0.001, (end_ms - start_ms) / 1000.0)
    config = settings(options)
    limit_ms: int | None = None
    if duration_ms is not None and int(duration_ms) > 0:
        limit_ms = int(duration_ms)
        if end_ms > limit_ms:
            raise AssessmentError(
                "The analysis window extends past the end of the recording.",
                "window_out_of_bounds",
            )

    def to_ms(offset_seconds: float) -> int:
        return int(round(start_ms + offset_seconds * 1000.0))

    # A model may round past a window edge or misremember a frame time. Up to a
    # quarter of the window (bounded to 1-3 s) that is rounding and is clamped;
    # anything further is an impossible timestamp and Bread rejects it.
    tolerance_ms = int(min(3000.0, max(1000.0, (end_ms - start_ms) * 0.25)))

    peak_offset = _offset_ms(payload, "peak_offset_seconds", "peakOffsetSeconds")
    peak_ms: int | None = None
    if peak_offset is not None:
        raw_peak = to_ms(peak_offset)
        if raw_peak < start_ms - tolerance_ms or raw_peak > end_ms + tolerance_ms:
            raise AssessmentError(
                f"peak_offset_seconds ({peak_offset}s) is outside the reviewed window "
                f"({round(duration_seconds, 2)}s).",
                "peak_out_of_bounds",
            )
        peak_ms = int(_clamp(raw_peak, start_ms, end_ms))
        if limit_ms is not None:
            peak_ms = min(peak_ms, limit_ms)

    if is_highlight and peak_ms is None:
        raise AssessmentError(
            "The model marked a highlight without a usable peak_offset_seconds.",
            "missing_peak",
        )

    clip_start_ms: int | None = None
    clip_end_ms: int | None = None
    if is_highlight and peak_ms is not None:
        raw_start = _offset_ms(payload, "start_offset_seconds", "startOffsetSeconds")
        raw_end = _offset_ms(payload, "end_offset_seconds", "endOffsetSeconds")
        slack = tolerance_ms / 1000.0
        if raw_start is not None and raw_start < -slack:
            raise AssessmentError("start_offset_seconds is before the window start.",
                                  "start_out_of_bounds")
        if raw_end is not None and raw_end > duration_seconds + slack:
            raise AssessmentError("end_offset_seconds is past the window end.",
                                  "end_out_of_bounds")
        clip_start = (to_ms(raw_start) if raw_start is not None
                      else peak_ms - int(round(float(config["pre_roll_seconds"]) * 1000)))
        clip_end = (to_ms(raw_end) if raw_end is not None
                    else peak_ms + int(round(float(config["post_roll_seconds"]) * 1000)))
        if clip_start > peak_ms + tolerance_ms or clip_end < peak_ms - tolerance_ms:
            raise AssessmentError(
                "The clip timestamps are not ordered as start <= peak <= end.",
                "invalid_timestamps",
            )
        clip_start_ms = int(_clamp(clip_start, start_ms, end_ms))
        clip_end_ms = int(_clamp(clip_end, start_ms, end_ms))
        clip_start_ms = min(clip_start_ms, peak_ms)
        clip_end_ms = max(clip_end_ms, peak_ms)
        if clip_end_ms <= clip_start_ms:
            raise AssessmentError(
                "The returned clip has no positive duration.", "zero_duration"
            )
        if limit_ms is not None and clip_end_ms > limit_ms:
            raise AssessmentError(
                "The returned clip extends past the end of the recording.",
                "clip_out_of_bounds",
            )
        clip_seconds = (clip_end_ms - clip_start_ms) / 1000.0
        if clip_seconds > float(config["max_clip_seconds"]) + 0.5:
            raise AssessmentError(
                f"The returned clip is {round(clip_seconds, 1)}s, longer than the "
                f"configured {round(float(config['max_clip_seconds']))}s maximum.",
                "clip_too_long",
            )

    focus = payload.get("visual_focus")
    focus_x: float | None = None
    focus_y: float | None = None
    if isinstance(focus, dict):
        raw_x, raw_y = focus.get("x"), focus.get("y")
        if (
            isinstance(raw_x, (int, float)) and not isinstance(raw_x, bool)
            and isinstance(raw_y, (int, float)) and not isinstance(raw_y, bool)
            and 0.0 <= float(raw_x) <= 1.0 and 0.0 <= float(raw_y) <= 1.0
        ):
            focus_x = round(float(raw_x), 4)
            focus_y = round(float(raw_y), 4)

    raw_confidence = _number(payload.get("confidence"))
    confidence = interest
    if raw_confidence is not None:
        # Accept either a 0-1 probability or a 0-100 score, normalized to 0-100.
        confidence = int(round(_clamp(
            raw_confidence * 100.0 if raw_confidence <= 1.0 else raw_confidence, 0.0, 100.0
        )))

    category = payload.get("category")
    if isinstance(category, str) and category.strip():
        token = category.strip().lower()
        if valid_event_token(token) and token != "none":
            event_type = token

    return {
        "is_highlight": is_highlight,
        "event_type": event_type if is_highlight else "none",
        "category": event_type if is_highlight else "none",
        "interest_score": interest,
        "confidence": confidence,
        "peak_ms": peak_ms,
        "clip_start_ms": clip_start_ms,
        "clip_end_ms": clip_end_ms,
        "reason": reason,
        "mostly_menu": bool(payload.get("mostly_menu")) if isinstance(
            payload.get("mostly_menu"), bool) else None,
        "focus_x": focus_x,
        "focus_y": focus_y,
    }


def clipped_event_allowed(assessment: dict[str, Any],
                          options: dict[str, Any] | None = None) -> bool:
    """Apply the user's include/exclude filters to a validated assessment."""
    if not assessment.get("is_highlight"):
        return False
    config = settings(options)
    event_type = str(assessment.get("event_type") or "other")
    if event_type in config["exclude_events"]:
        return False
    if config["include_events"] and event_type not in config["include_events"]:
        return False
    return True


def _clip_bounds(item: dict[str, Any]) -> tuple[int, int]:
    """Clip bounds from either the snake_case assessment or the camelCase result."""
    start = _pick(item, "clip_start_ms", "clipStartMs", 0)
    end = _pick(item, "clip_end_ms", "clipEndMs", 0)
    return int(start or 0), int(end or 0)


def overlap_ratio(left: dict[str, Any], right: dict[str, Any]) -> float:
    """Shared duration over the shorter clip, in 0..1.

    Used both to merge duplicate detections across windows and to avoid
    persisting the same moment twice when a job is retried.
    """
    left_start, left_end = _clip_bounds(left)
    right_start, right_end = _clip_bounds(right)
    shared = min(left_end, right_end) - max(left_start, right_start)
    if shared <= 0:
        return 0.0
    shorter = min(left_end - left_start, right_end - right_start)
    if shorter <= 0:
        return 0.0
    return shared / shorter


def merge_candidates(
    items: list[dict[str, Any]], max_overlap: float = 0.6
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically fold overlapping highlights into one.

    Order is by combined score, then peak time, then window start, so the same
    input always produces the same output. The first item wins its overlap
    group; later duplicates are returned separately instead of being dropped
    silently, so the caller can report them.
    """
    def highlight(item: dict[str, Any]) -> bool:
        return bool(_pick(item, "is_highlight", "isHighlight", False))

    def score(item: dict[str, Any]) -> int:
        return int(_pick(item, "combinedScore", "combined_score", 0) or 0)

    highlights = [item for item in items if highlight(item)]
    others = [item for item in items if not highlight(item)]
    ordered = sorted(
        highlights,
        key=lambda item: (
            -score(item),
            int(_pick(item, "peakMs", "peak_ms", 0) or 0),
            int(_pick(item, "windowStartMs", "window_start_ms", 0) or 0),
        ),
    )
    kept: list[dict[str, Any]] = []
    merged: list[dict[str, Any]] = []
    for item in ordered:
        duplicate = next(
            (existing for existing in kept
             if overlap_ratio(existing, item) >= max_overlap), None,
        )
        if duplicate is not None:
            if score(item) > score(duplicate):
                duplicate["mergedPeaks"] = [
                    *(duplicate.get("mergedPeaks") or []),
                    int(_pick(item, "peakMs", "peak_ms", 0) or 0),
                ]
            merged.append(item)
            continue
        kept.append(item)
    kept.sort(key=lambda item: int(_pick(item, "peakMs", "peak_ms", 0) or 0))
    return kept + others, merged


def fuse(local_score: int, assessment: dict[str, Any] | None,
         config: dict[str, Any] | None = None) -> int:
    """Combine the local ranking score with semantic evidence.

    The local detector stays the baseline: without an assessment the score is
    untouched, and a locally strong visual-only highlight is never discarded
    just because the model was unsure about audio or speech.
    """
    local = int(_clamp(float(local_score), 0.0, 100.0))
    if not assessment:
        return local
    if not assessment.get("is_highlight"):
        return int(round(local * 0.45))
    options = settings(config)
    combined = local * float(options["local_weight"]) + assessment["interest_score"] * float(
        options["ai_weight"])
    if assessment.get("mostly_menu"):
        combined *= 0.7
    return int(round(_clamp(combined, 0.0, 100.0)))


def build_title(assessment: dict[str, Any]) -> str | None:
    """A title made only from what the model actually returned."""
    if not assessment or not assessment.get("is_highlight"):
        return None
    label = EVENT_LABELS.get(assessment.get("event_type", "other"), "Highlight")
    reason = (assessment.get("reason") or "").strip().rstrip(".")
    if not reason:
        return label
    short = reason if len(reason) <= 72 else reason[:69].rstrip() + "…"
    if short.lower().startswith(label.lower()):
        return short
    return f"{label} — {short}"
