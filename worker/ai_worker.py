"""Optional multi-provider AI assessment worker.

Launched by the Rust host *after* the local analysis completes. Bread's
deterministic pipeline stays the preparation layer; this worker only asks the
selected provider to judge prepared evidence and reports normalized results as
JSONL events.

The API key is read from the first stdin line (JSON), so it is never part of a
command line, an environment block or a file on disk. Each provider adapter owns
its own protocol: Gemini keeps native video, Groq and custom endpoints use
sampled frames or text evidence. Nothing here silently switches provider or
falls back to local-only ranking.

Entry points:
  --request <file>     run an analysis request (provider config inside the file)
  --session <file> --probe text|image|video   capability / connection test
  --session <file> --models                   model discovery
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any

from bread_worker import ai, evidence as evidence_builder, media
from bread_worker.frames import extract_frames
from bread_worker.providers import (
    CancelledError,
    ProviderError,
    ProviderProfile,
    RateLimitedError,
    create_adapter,
    resolve_input_mode,
)
from bread_worker.providers.base import (
    INPUT_MODE_LABELS,
    NATIVE_VIDEO,
    SAMPLED_FRAMES,
    TEXT_ASSISTED,
)

_lock = threading.Lock()

# The Rust host parses worker events as UTF-8. Windows otherwise encodes piped
# stdout with the active code page, which corrupts JSON once a title, reason or
# path contains a non-ASCII character.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def send(event_type: str, **data: Any) -> None:
    line = json.dumps({"type": event_type, **data}, separators=(",", ":"),
                      ensure_ascii=True) + "\n"
    with _lock:
        sys.stdout.write(line)
        sys.stdout.flush()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def read_key(stream, timeout_seconds: float = 20.0) -> str:
    """Block until the host sends the API key as the first control line."""
    holder: dict[str, Any] = {}
    ready = threading.Event()

    def reader() -> None:
        try:
            line = stream.readline()
        except (OSError, ValueError):
            line = ""
        if line:
            try:
                holder["key"] = str(json.loads(line).get("apiKey") or "")
            except (json.JSONDecodeError, AttributeError):
                holder["key"] = ""
        ready.set()

    threading.Thread(target=reader, daemon=True).start()
    if not ready.wait(timeout_seconds):
        return ""
    return (holder.get("key") or "").strip()


def watch_for_cancel(stream, cancelled: threading.Event) -> None:
    """Consume control lines after the key; EOF also means the host is gone."""
    def reader() -> None:
        for line in stream:
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                continue
            if command.get("command") == "cancel":
                break
        cancelled.set()

    threading.Thread(target=reader, daemon=True).start()


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def extract_segment(source: str, info: dict[str, Any], window: dict[str, Any],
                    destination: Path, max_width: int) -> Path:
    """Cut one short, low-bitrate segment. The original is never modified."""
    start_ms = int(window["start_ms"])
    end_ms = int(window["end_ms"])
    duration = max(0.5, (end_ms - start_ms) / 1000.0)
    width = int(info.get("display_width") or info.get("width") or 0)
    height = int(info.get("display_height") or info.get("height") or 0)
    if width < 2 or height < 2:
        raise media.MediaError("video_track_missing",
                               "The recording has no usable video dimensions.")
    target_width = min(max(240, int(max_width)), width)
    target_height = _even(target_width * height / width)
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-accurate_seek", "-ss", f"{start_ms / 1000:.3f}", "-i", source,
        "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", f"scale={_even(target_width)}:{target_height}:flags=fast_bilinear",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-ac", "2", "-ar", "44100",
        "-movflags", "+faststart", "-f", "mp4", str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        detail = (result.stderr or "").strip()[-300:]
        raise media.MediaError("segment_failed",
                               f"The analysis segment could not be cut. {detail}".strip())
    return destination


def _progress(index: int, total: int, fraction: float) -> int:
    if total <= 0:
        return 0
    return int(max(0.0, min(100.0, ((index + fraction) / total) * 100.0)))


def _match_candidate(window: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe the local candidate a window came from, when it has one."""
    candidate_id = window.get("candidate_id")
    for candidate in candidates or []:
        if candidate_id is not None and candidate.get("id") == candidate_id:
            return {
                "description": str(candidate.get("explanation") or "")[:400],
                "signals": list(candidate.get("signals") or []),
            }
    return {}


def assess_window(adapter, mode: str, source: str, info: dict[str, Any] | None,
                  window: dict[str, Any], transcript: list[dict[str, Any]],
                  temporary: Path, options: dict[str, Any],
                  cancelled: threading.Event, index: int, total: int,
                  job_id: str, reasoning=None,
                  candidates: list[dict[str, Any]] | None = None,
                  duration_ms: int = 0) -> dict[str, Any]:
    """One window: prepare the declared input, ask one provider, validate."""
    if cancelled.is_set():
        raise CancelledError()
    provider = adapter.display_name
    models = [adapter.model] + ([reasoning.model] if reasoning is not None else [])
    local = _match_candidate(window, candidates or [])
    window = {**window, "local_description": local.get("description", "")}

    # Prepare the evidence once; only the request is repeated on a bad reply.
    segment: Path | None = None
    frames: list[dict[str, Any]] = []
    package: dict[str, Any] = {}
    cues: list[dict[str, Any]] = []
    if mode == NATIVE_VIDEO:
        segment = temporary / f"window-{index:02d}.mp4"
        send("ai_progress", jobId=job_id, stage="extracting",
             progress=_progress(index, total, 0.0), window=index, total=total)
        try:
            extract_segment(source, info or {}, window, segment,
                            int(options["segment_max_width"]))
        except Exception:
            segment.unlink(missing_ok=True)
            raise
    elif mode == SAMPLED_FRAMES:
        cues = evidence_builder.transcript_cues(transcript, window)
        limit = int(getattr(adapter.profile, "max_images", 3) or 3)
        count = int(options["frames_per_window"])
        # A window the local detector already suspects gets one extra frame: the
        # extra density is spent on the moment most likely to matter.
        if window.get("origin") == "candidate" and int(window.get("local_score") or 0) >= 60:
            count += 1
        count = max(1, min(count, limit))
        send("ai_progress", jobId=job_id, stage="extracting_frames",
             progress=_progress(index, total, 0.0), window=index, total=total)
        frames = extract_frames(source, info or {}, window, count,
                                int(options["segment_max_width"]),
                                peak_ms=window.get("peak_ms"))
    else:
        package = evidence_builder.build(window, transcript, options)

    attempts = max(1, min(3, int(options.get("response_attempts", 2))))
    correction = ""
    assessment: dict[str, Any] | None = None
    raw = ""
    try:
        for attempt in range(attempts):
            if cancelled.is_set():
                raise CancelledError()
            if mode == NATIVE_VIDEO:
                send("ai_progress", jobId=job_id, stage="assessing",
                     progress=_progress(index, total, 0.4), window=index, total=total)
                raw = adapter.assess_video(
                    str(segment), ai.build_prompt(window, options) + correction
                )
            elif mode == SAMPLED_FRAMES:
                send("ai_progress", jobId=job_id, stage="assessing",
                     progress=_progress(index, total, 0.35), window=index, total=total)
                raw = adapter.assess_frames(
                    frames,
                    ai.build_frame_prompt(window, frames, cues, options) + correction,
                )
                if reasoning is not None:
                    if cancelled.is_set():
                        raise CancelledError()
                    send("ai_progress", jobId=job_id, stage="reasoning",
                         progress=_progress(index, total, 0.65), window=index, total=total)
                    raw = reasoning.assess_text(
                        ai.build_reasoning_prompt(
                            window, raw,
                            evidence_builder.render(
                                package or evidence_builder.build(window, transcript, options)
                            ),
                            options,
                        ) + correction
                    )
            else:
                send("ai_progress", jobId=job_id, stage="assessing",
                     progress=_progress(index, total, 0.2), window=index, total=total)
                raw = adapter.assess_text(
                    evidence_builder.prompt(package, options) + correction
                )
            if cancelled.is_set():
                raise CancelledError()
            try:
                assessment = ai.parse_assessment(
                    raw, window, duration_ms=duration_ms or None, options=options
                )
                break
            except ai.AssessmentError as error:
                # A malformed reply is retried with the reason it was refused.
                # If it stays invalid the window is rejected: Bread never
                # invents a candidate from a reply it could not validate.
                correction = (
                    f"\n\nYour previous reply was rejected: {error}. Reply again with "
                    "exactly one JSON object using the keys in the example above, "
                    "with start <= peak <= end inside this window."
                )
                if attempt + 1 >= attempts:
                    raise
    finally:
        if segment is not None:
            segment.unlink(missing_ok=True)

    if assessment is None:
        raise ai.AssessmentError("The model returned no usable assessment.",
                                 "no_assessment")
    item = ai.normalized_result(assessment, window, provider=provider,
                                model=adapter.model, input_mode=mode, models=models)
    item["combinedScore"] = ai.fuse(int(window.get("local_score", 0)), assessment, options)
    item["windowStartMs"] = int(window["start_ms"])
    item["windowEndMs"] = int(window["end_ms"])
    item["candidateId"] = window.get("candidate_id")
    item["origin"] = window.get("origin", "candidate")
    item["localScore"] = int(window.get("local_score") or 0)
    item["local"] = bool(getattr(adapter.profile, "is_local", False))
    if item["isHighlight"] and not ai.clipped_event_allowed(assessment, options):
        # The user excluded this event type: keep the assessment as evidence but
        # never let it become or promote a candidate.
        item["isHighlight"] = False
        item["filtered"] = "excluded_event"
    return item


def _finish(job_id: str, provider: str, model: str, mode: str, models: list[str],
            total: int, assessed: int, failed: int, rejected: int, **flags: Any) -> None:
    send("ai_complete", jobId=job_id, assessed=assessed, failed=failed,
         rejected=rejected, total=total, model=model, provider=provider,
         inputMode=mode, inputModeLabel=INPUT_MODE_LABELS.get(mode, mode),
         models=models, **flags)


def _reject(job_id: str, window: dict[str, Any], error: ProviderError | Exception,
            provider: str, model: str, mode: str) -> None:
    code = getattr(error, "code", "unexpected_error")
    send("ai_item", jobId=job_id, item={
        "candidateId": window.get("candidate_id"),
        "windowStartMs": int(window["start_ms"]),
        "windowEndMs": int(window["end_ms"]),
        "origin": window.get("origin", "candidate"),
        "rejected": True,
        "code": code,
        "message": str(error)[:400],
        "provider": provider,
        "model": model,
        "inputMode": mode,
    })


def run(request: dict[str, Any], api_key: str, cancelled: threading.Event,
        adapter_factory=None) -> int:
    options = ai.settings({"ai": request.get("ai") or {}})
    job_id = str(request.get("jobId") or "")
    profile = ProviderProfile.from_dict(request.get("provider"))
    provider_label = profile.name or "The selected provider"
    model_label = profile.model or "the selected model"

    if not request.get("enabled", True):
        send("error", jobId=job_id, code="cloud_disabled",
             message="AI analysis is turned off. Local analysis is unaffected.",
             provider=provider_label)
        return 1
    # A loopback endpoint (Ollama) authenticates nobody, so an empty key is the
    # correct configuration for it. Every cloud provider still requires one.
    if not api_key and profile.requires_key:
        send("error", jobId=job_id, code="missing_key",
             message=(f"No API key is stored for {provider_label}. Add one in AI "
                      "Providers and test the connection. Local analysis is unaffected."),
             provider=provider_label)
        return 1

    adapter = reasoning = None
    try:
        mode = resolve_input_mode(profile, request.get("inputMode"))
        adapter = ((adapter_factory(profile, api_key)) if adapter_factory is not None
                   else create_adapter(profile, api_key))
        reasoning_model = (request.get("reasoningModel") or profile.reasoning_model or "").strip()
        if reasoning_model and mode != TEXT_ASSISTED:
            from bread_worker.providers.base import TEXT_INPUT

            if TEXT_INPUT not in profile.capabilities:
                raise ProviderError(
                    f"{provider_label} cannot run the contextual reasoning pass because "
                    "text input is not configured.",
                    code="unsupported_capability",
                )
            reasoning = adapter.with_model(reasoning_model)
    except ProviderError as error:
        send("error", jobId=job_id, code=error.code, message=str(error),
             provider=provider_label, model=model_label)
        return 1

    transcript = request.get("transcript") or []
    windows = ai.plan_windows(request.get("candidates") or [],
                              int(request.get("durationMs") or 0), options)
    model = adapter.model
    models = [model] + ([reasoning.model] if reasoning is not None else [])

    if not windows:
        _finish(job_id, provider_label, model, mode, models, 0, 0, 0, 0,
                message="No candidate windows were available for review.")
        return 0

    info: dict[str, Any] | None = None
    try:
        if mode != TEXT_ASSISTED:
            info = media.inspect_media(str(request.get("source") or ""))
    except media.MediaError as error:
        send("error", jobId=job_id, code=error.code, message=str(error),
             provider=provider_label, model=model)
        return 1

    total = len(windows)
    send("ai_started", jobId=job_id, total=total, model=model,
         provider=provider_label, inputMode=mode,
         inputModeLabel=INPUT_MODE_LABELS.get(mode, mode), models=models,
         local=profile.is_local, maxClips=int(options["max_clips"]))
    assessed = failed = rejected = 0
    highlights = 0
    max_clips = int(options["max_clips"])
    last_error = ""

    with tempfile.TemporaryDirectory(prefix="bread-ai-") as temporary_name:
        temporary = Path(temporary_name)
        for index, window in enumerate(windows):
            try:
                if cancelled.is_set():
                    raise CancelledError()
                item = assess_window(adapter, mode, str(request.get("source") or ""),
                                     info, window, transcript, temporary, options,
                                     cancelled, index, total, job_id,
                                     reasoning=reasoning,
                                     candidates=request.get("candidates") or [],
                                     duration_ms=int(request.get("durationMs") or 0))
                # Windows are reviewed strongest-first, so the cap keeps the
                # best-scored moments and never depends on iteration luck.
                item["clipAllowed"] = True
                if item.get("isHighlight"):
                    if highlights >= max_clips:
                        item["clipAllowed"] = False
                        item["filtered"] = "clip_limit"
                    else:
                        highlights += 1
                assessed += 1
                send("ai_item", jobId=job_id, item=item)
            except CancelledError:
                _finish(job_id, provider_label, model, mode, models, total,
                        assessed, failed, rejected, cancelled=True,
                        message="AI analysis was stopped. Local results are unchanged.")
                return 2
            except RateLimitedError as error:
                _finish(job_id, provider_label, model, mode, models, total,
                        assessed, failed, rejected, rateLimited=True,
                        message=str(error))
                return 1
            except ai.AssessmentError as error:
                rejected += 1
                last_error = str(error)
                _reject(job_id, window, error, provider_label, model, mode)
            except ProviderError as error:
                failed += 1
                last_error = str(error)
                _reject(job_id, window, error, provider_label, model, mode)
            except Exception as error:  # An optional step must never crash the app.
                log(f"Unexpected AI analysis failure: {traceback.format_exc()}")
                failed += 1
                last_error = str(error)
                _reject(job_id, window, error, provider_label, model, mode)

    summary = f"{provider_label} returned no usable assessments."
    if last_error:
        summary = f"{provider_label} could not review the selected window: {last_error}"
    _finish(job_id, provider_label, model, mode, models, total, assessed, failed,
            rejected, message=None if assessed else summary)
    return 0


# --------------------------------------------------------------- diagnostics
PROBES = ("text", "image", "video")


def _probe_adapter(session: dict[str, Any], api_key: str):
    profile = ProviderProfile.from_dict(session.get("provider"))
    return create_adapter(profile, api_key), profile


def run_probe(session: dict[str, Any], api_key: str) -> int:
    probe = str(session.get("probe") or "text").lower()
    if probe not in PROBES:
        send("probe", ok=False, probe=probe, code="bad_request",
             message=f"Unknown capability test '{probe}'.")
        return 1
    profile = ProviderProfile.from_dict(session.get("provider"))
    if not api_key and profile.requires_key:
        send("probe", ok=False, probe=probe, code="missing_key",
             message="No API key is stored for this provider. Save a key first.")
        return 1
    try:
        adapter, profile = _probe_adapter(session, api_key)
        method = {"text": adapter.probe_text, "image": adapter.probe_image,
                  "video": adapter.probe_video}[probe]
        result = method()
    except ProviderError as error:
        send("probe", ok=False, probe=probe, code=error.code, status=error.status,
             retryable=error.retryable, message=str(error),
             provider=(session.get("provider") or {}).get("name") or "Provider",
             model=(session.get("provider") or {}).get("model") or "")
        return 1
    payload = {"ok": True, "probe": probe,
               "provider": profile.name, "model": adapter.model,
               "capabilities": list(result.get("capabilities") or []),
               "latencyMs": result.get("latencyMs"),
               "message": result.get("message") or "The capability test succeeded."}
    send("probe", **payload)
    return 0


def run_models(session: dict[str, Any], api_key: str) -> int:
    profile = ProviderProfile.from_dict(session.get("provider"))
    if not api_key and profile.requires_key:
        send("models", ok=False, code="missing_key",
             message="No API key is stored for this provider. Save a key first.")
        return 1
    try:
        adapter, profile = _probe_adapter(session, api_key)
        models = adapter.list_models()
    except ProviderError as error:
        send("models", ok=False, code=error.code, status=error.status,
             message=str(error))
        return 1
    send("models", ok=True, provider=profile.name, models=models)
    return 0


def _load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bread optional AI analysis worker")
    parser.add_argument("--request", help="Path to the AI analysis request JSON")
    parser.add_argument("--session", help="Path to a provider session JSON (no secrets)")
    parser.add_argument("--probe", choices=PROBES,
                        help="Run one capability test and exit")
    parser.add_argument("--models", action="store_true",
                        help="Discover the provider's model list and exit")
    parser.add_argument("--test-connection", action="store_true",
                        help="Alias for --probe text")
    args = parser.parse_args(argv)

    api_key = read_key(sys.stdin)
    cancelled = threading.Event()
    watch_for_cancel(sys.stdin, cancelled)

    if args.test_connection and not args.probe:
        args.probe = "text"

    if args.probe or args.models:
        session: dict[str, Any] = {}
        event_type = "probe" if args.probe else "models"
        if args.session:
            try:
                session = _load_json(args.session)
            except (OSError, json.JSONDecodeError) as error:
                send(event_type, ok=False, code="bad_request",
                     message=f"The provider session could not be read: {error}")
                return 1
        if args.probe:
            session["probe"] = args.probe
            return run_probe(session, api_key)
        return run_models(session, api_key)

    if not args.request:
        parser.error("--request is required unless a probe or --models is used")

    try:
        request = _load_json(args.request)
    except (OSError, json.JSONDecodeError) as error:
        send("error", jobId="", code="bad_request",
             message=f"The AI analysis request could not be read: {error}")
        return 1

    return run(request, api_key, cancelled)


if __name__ == "__main__":
    raise SystemExit(main())
