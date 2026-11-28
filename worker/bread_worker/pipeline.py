"""Bread's analysis pipeline: ClipsAI is the only candidate engine.

Stages: probe the recording, decode audio with FFmpeg, transcribe locally with
Faster-Whisper word timestamps, build ClipsAI's transcription, run the upstream
``ClipFinder`` (sentence embeddings + TextTiling), convert its clips into Bread
candidates, then render the optional preview MP4s.

No audio-peak detector, visual frame-difference detector, lexical segmentation,
signal fusion or AI re-ranking participates in candidate selection.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from . import ANALYSIS_VERSION
from . import analysis, clips, media, speech, titles
from .clipsai_adapter import build_transcription
from .embeddings import EmbeddingModelMissing, create_embedder
from .protocol import log


def _heartbeat(stop: threading.Event, emit: Callable[..., None], stage: str, progress: int) -> None:
    """Keep the desktop host's idle timer alive while a model works quietly."""
    while not stop.wait(10):
        try:
            emit("progress", stage=stage, progress=progress)
        except OSError:
            return


def _require_not_cancelled(cancelled: threading.Event) -> None:
    if cancelled.is_set():
        raise InterruptedError("Analysis cancelled.")


def analyze(path: str, cancelled: threading.Event, emit: Callable[..., None],
            config: dict | None = None, output_dir: str | None = None) -> None:
    config = config or {}
    started = time.monotonic()
    emit("stage", stage="inspecting", progress=1)
    info = media.inspect_media(path)
    notices: list[str] = []
    duration_ms = int(round(float(info["duration_seconds"] or 0.0) * 1000))

    def finish(candidate_count: int, transcript: list[dict], segmentation: dict,
               meta: dict) -> None:
        emit(
            "complete", progress=100, duration_seconds=info["duration_seconds"],
            duration_ms=duration_ms, candidate_count=candidate_count,
            analysis_version=ANALYSIS_VERSION, notices=notices,
            transcript=transcript, segmentation=segmentation,
            capabilities={
                "audio": bool(info["has_audio"]),
                "speech": bool(transcript),
                "transcription": bool(transcript),
                "visual": False,
            },
            stats=dict(meta, total_seconds=round(time.monotonic() - started, 2)),
        )

    if not info["has_audio"]:
        notices.append(
            "This recording has no audio track. ClipsAI finds speech-based clips, "
            "so there is nothing to transcribe or segment."
        )
        finish(0, [], {"engine": analysis.ENGINE, "engine_version": analysis.ENGINE_VERSION,
                       "sentences": [], "sentence_count": 0, "candidate_count": 0, "text": ""},
               {"engine": analysis.ENGINE, "engine_version": analysis.ENGINE_VERSION})
        return

    emit("stage", stage="extracting_audio", progress=3)
    audio_path = speech.extract_audio(path, cancelled)
    try:
        emit("stage", stage="extracting_audio", progress=8)
        _require_not_cancelled(cancelled)

        transcription_settings = config.get("transcription") or {}
        model_path = speech.resolve_model_path(transcription_settings)
        if model_path is None or not speech.transcription_available(transcription_settings):
            raise speech.SpeechModelMissing(
                "No local Whisper model is available. Bread needs a Faster-Whisper model "
                "directory (for example .models/faster-whisper-base.en) or the "
                "BREAD_WHISPER_MODEL environment variable; nothing is downloaded automatically."
            )

        emit("stage", stage="transcribing", progress=10)
        stop = threading.Event()
        heartbeat = threading.Thread(
            target=_heartbeat, args=(stop, emit, "transcribing", 40), daemon=True)
        heartbeat.start()
        try:
            result = speech.transcribe_cached(
                path, audio_path, cancelled,
                lambda percent, message: emit(
                    "progress", stage="transcribing",
                    progress=10 + int(percent / 100 * 55),
                ),
                transcription_settings, model_path,
            )
        finally:
            stop.set()
            heartbeat.join(timeout=2)
        _require_not_cancelled(cancelled)
    finally:
        audio_path.unlink(missing_ok=True)

    transcript = result["segments"]
    if result.get("cached"):
        notices.append("Reused the cached local transcript for this recording.")
    if result.get("device") == "cpu" and str(transcription_settings.get("device") or "auto").lower() in {"cuda", "gpu"}:
        notices.append("CUDA was requested but no usable CUDA device was found; CPU was used.")
    elif "fell back" in str(result.get("device_reason") or "") or "could not run" in str(result.get("device_reason") or ""):
        notices.append(f"Transcription device: {result.get('device_reason')}.")
    if not transcript:
        notices.append(
            "ClipsAI found no speech in this recording, so no speech-based clips were produced."
        )
        finish(0, [], {
            "engine": analysis.ENGINE, "engine_version": analysis.ENGINE_VERSION,
            "sentences": [], "sentence_count": 0, "candidate_count": 0, "text": "",
            "language": result.get("language"),
        }, {
            "engine": analysis.ENGINE, "engine_version": analysis.ENGINE_VERSION,
            "model": result.get("model"), "device": result.get("device"),
            "compute_type": result.get("compute_type"), "language": result.get("language"),
            "word_count": 0,
        })
        return

    emit("stage", stage="segmenting", progress=68)
    transcription = build_transcription(transcript, result.get("language"))
    emit("progress", stage="segmenting", progress=72)
    _require_not_cancelled(cancelled)

    emit("stage", stage="finding_topics", progress=74)
    try:
        embedder, embedding_meta = create_embedder(config.get("clipsai") or {})
    except EmbeddingModelMissing:
        raise
    except ImportError as exc:
        raise EmbeddingModelMissing(
            "sentence-transformers is not installed, so ClipsAI topic detection cannot run. "
            "Install worker/requirements-optional.txt."
        ) from exc
    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(stop, emit, "finding_topics", 80), daemon=True)
    heartbeat.start()
    try:
        found = analysis.find_clips(transcription, config, embedder)
    finally:
        stop.set()
        heartbeat.join(timeout=2)
    _require_not_cancelled(cancelled)
    emit("progress", stage="finding_topics", progress=86)

    emit("stage", stage="selecting_clips", progress=88)
    candidates = analysis.build_candidates(found, transcription, duration_ms, config, cancelled)
    segmentation = analysis.segmentation_summary(transcription, candidates)
    emit("progress", stage="selecting_clips", progress=90)

    if not candidates:
        notices.append(
            "ClipsAI segmented the transcript but no segment met Bread's minimum "
            "duration and speech coverage."
        )

    if output_dir and candidates:
        emit("stage", stage="rendering_clips", progress=92)
    for index, candidate in enumerate(candidates, start=1):
        title, title_source = titles.generate(candidate, transcript)
        candidate["title"] = title
        candidate["title_source"] = title_source
        if output_dir:
            try:
                candidate["clip_path"] = clips.render(path, output_dir, candidate, title, index)
            except RuntimeError as exc:
                candidate["clip_path"] = None
                notices.append(str(exc))
            emit("progress", stage="rendering_clips", progress=92 + int(index / len(candidates) * 7))
        emit("candidate", candidate=candidate)

    meta = {
        "engine": analysis.ENGINE,
        "engine_version": analysis.ENGINE_VERSION,
        "model": result.get("model"),
        "embedding_model": embedding_meta.get("model"),
        "device": result.get("device"),
        "compute_type": result.get("compute_type"),
        "device_reason": result.get("device_reason"),
        "embedding_device": embedding_meta.get("device"),
        "language": result.get("language"),
        "word_count": result.get("word_count"),
        "transcript_cached": bool(result.get("cached")),
        "raw_clip_count": len(found),
    }
    try:
        embedder.unload()
    except Exception:
        log("Embedding model unload failed; the process is exiting anyway.")
    finish(len(candidates), transcript, segmentation, meta)
