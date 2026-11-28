"""Audio extraction and local Whisper transcription for the ClipsAI pipeline.

ClipsAI's own ``Transcriber`` wraps WhisperX. WhisperX is not installable as a
pinned Windows/Python 3.12 dependency here (torch/torchaudio/pyannote pins), so
Bread runs its underlying engine, Faster-Whisper, with word timestamps and the
same word-level output contract. See ``docs/CLIPSAI.md`` for measurements.

Everything is local: FFmpeg decodes to a temporary 16 kHz mono WAV, the model
runs on CPU or CUDA, and the temporary file is always removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

from .models import find_model_dir
from .protocol import log

MODEL_NAMES = (
    "faster-whisper-base.en",
    "faster-whisper-small.en",
    "faster-whisper-base",
    "faster-whisper-small",
)
SAMPLE_RATE = 16000


class SpeechError(RuntimeError):
    code = "speech_failed"


class SpeechModelMissing(SpeechError):
    code = "whisper_model_missing"


class SpeechModelLoadError(SpeechError):
    code = "whisper_model_load_failed"


class AudioExtractionError(SpeechError):
    code = "audio_extraction_failed"


def resolve_model_path(settings: dict | None = None) -> Path | None:
    """Find a local Faster-Whisper model directory."""
    explicit = os.environ.get("BREAD_WHISPER_MODEL", "").strip()
    if explicit:
        path = Path(explicit)
        return path if (path / "model.bin").is_file() else None
    configured = str((settings or {}).get("model") or "").strip()
    names = [f"faster-whisper-{configured}"] if configured else []
    names.extend(MODEL_NAMES)
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return find_model_dir(seen, "model.bin")


def transcription_available(settings: dict | None = None) -> bool:
    """True when a local Whisper model and Faster-Whisper are both available."""
    if resolve_model_path(settings) is None:
        return False
    try:
        import faster_whisper  # noqa: F401

        return True
    except Exception:
        return False


def _cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def device_plan(settings: dict | None = None) -> tuple[str, str, str]:
    """Return ``(device, compute_type, reason)`` for Faster-Whisper."""
    settings = settings or {}
    preference = str(settings.get("device") or "auto").lower()
    configured_compute = str(settings.get("compute_type") or "auto").lower()
    if os.environ.get("BREAD_FORCE_CPU", "").strip() in {"1", "true", "yes"}:
        preference = "cpu"
    cuda_count = _cuda_device_count() if preference in {"auto", "cuda", "gpu"} else 0
    if cuda_count > 0:
        compute = "float16" if configured_compute in {"auto", "float16"} else configured_compute
        return "cuda", compute, f"CUDA ({cuda_count} device(s)) via ctranslate2"
    if preference in {"cuda", "gpu"}:
        return "cpu", "int8", "CUDA was requested but ctranslate2 reports no usable CUDA device"
    compute = "int8" if configured_compute in {"auto", "int8"} else configured_compute
    return "cpu", compute, "CPU inference"


def _cache_dir() -> Path:
    explicit = os.environ.get("BREAD_TRANSCRIPT_CACHE", "").strip()
    return Path(explicit) if explicit else Path(tempfile.gettempdir()) / "bread-transcripts"


def cache_key(source: str, model_path: Path, device: str, compute_type: str,
              settings: dict) -> str:
    digest = hashlib.sha256()
    try:
        stat = Path(source).stat()
        digest.update(f"{Path(source).resolve()}|{stat.st_size}|{int(stat.st_mtime)}".encode())
    except OSError:
        digest.update(str(source).encode())
    digest.update(str(model_path.resolve()).encode())
    digest.update(f"|{device}|{compute_type}|{settings.get('beam_size')}|{settings.get('language')}".encode())
    digest.update(b"|faster-whisper|word_timestamps|vad_filter")
    return digest.hexdigest()


def extract_audio(source: str, cancelled: threading.Event,
                  destination: Path | None = None) -> Path:
    """Decode any supported recording to a temporary 16 kHz mono WAV."""
    if cancelled.is_set():
        raise InterruptedError("Analysis cancelled.")
    handle = None
    if destination is None:
        handle, name = tempfile.mkstemp(prefix="bread-audio-", suffix=".wav")
        os.close(handle)
        destination = Path(name)
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", source,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(destination),
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise AudioExtractionError(
            "FFmpeg is missing. Install FFmpeg and add ffmpeg to PATH."
        ) from exc

    def stop_on_cancel() -> None:
        cancelled.wait()
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass

    threading.Thread(target=stop_on_cancel, daemon=True).start()
    try:
        _, stderr = process.communicate()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if cancelled.is_set():
        destination.unlink(missing_ok=True)
        raise InterruptedError("Analysis cancelled.")
    if process.returncode != 0:
        destination.unlink(missing_ok=True)
        detail = (stderr or b"").decode("utf-8", errors="replace").strip()
        raise AudioExtractionError(f"FFmpeg could not extract audio: {detail[-400:] or 'unknown error'}")
    if not destination.is_file() or destination.stat().st_size <= 44:
        destination.unlink(missing_ok=True)
        raise AudioExtractionError("The recording has no decodable audio samples.")
    return destination


def load_model(model_path: Path, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise SpeechModelLoadError(
            "Faster-Whisper is not installed. Install worker/requirements-optional.txt."
        ) from exc
    try:
        return WhisperModel(
            str(model_path), device=device, compute_type=compute_type,
            cpu_threads=max(1, min(6, os.cpu_count() or 1)), num_workers=1,
            local_files_only=True,
        )
    except Exception as exc:
        raise SpeechModelLoadError(
            f"The local Whisper model could not be loaded on {device} ({compute_type}): "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _cuda_runtime_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(token in message for token in (
        "cublas", "cudnn", "cuda", "gpu", "no kernel image", "device-side",
    ))


def _run_model(model, audio_path: Path, cancelled: threading.Event,
               progress: Callable[[int, str], None], settings: dict,
               device: str, compute_type: str, reason: str, model_path: Path) -> dict:
    language = settings.get("language") or None
    segments_iter = None
    try:
        segments_iter, info = model.transcribe(
            str(audio_path),
            beam_size=int(settings.get("beam_size") or 1),
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=True,
            condition_on_previous_text=False,
            language=language,
        )
        total = float(getattr(info, "duration", 0.0) or 0.0)
        segments: list[dict] = []
        words_total = 0
        for segment in segments_iter:
            if cancelled.is_set():
                raise InterruptedError("Analysis cancelled.")
            text = (segment.text or "").strip()
            words = []
            for word in getattr(segment, "words", None) or []:
                token = str(getattr(word, "word", "")).strip()
                if not token:
                    continue
                words.append({
                    "word": token,
                    "start_seconds": float(word.start or 0.0),
                    "end_seconds": float(word.end or word.start or 0.0),
                })
            if text:
                segments.append({
                    "start_seconds": float(segment.start or 0.0),
                    "end_seconds": float(segment.end or segment.start or 0.0),
                    "text": text,
                    "language": getattr(info, "language", None),
                    "words": words,
                })
                words_total += len(words)
            percent = 0
            if total > 0:
                percent = min(99, int(float(segment.end or 0.0) / total * 100))
            progress(percent, f"Transcribed {len(segments)} speech segments")
        return {
            "segments": segments,
            "language": getattr(info, "language", None),
            "duration_seconds": total,
            "device": device,
            "compute_type": compute_type,
            "device_reason": reason,
            "model": model_path.name,
            "word_count": words_total,
        }
    finally:
        del segments_iter


def transcribe(audio_path: Path, cancelled: threading.Event,
               progress: Callable[[int, str], None], settings: dict | None = None,
               model_path: Path | None = None) -> dict:
    """Transcribe a WAV file into word-timestamped segments.

    GPU inference is attempted when CUDA looks usable. If the CUDA runtime is
    incomplete (for example cuBLAS is missing on a machine whose driver still
    reports a device) the same transcription is retried on CPU and the fallback
    is reported, never hidden.
    """
    settings = settings or {}
    model_path = model_path or resolve_model_path(settings)
    if model_path is None:
        raise SpeechModelMissing(
            "No local Whisper model was found. Place faster-whisper-base.en under "
            ".models or set BREAD_WHISPER_MODEL to a local model directory."
        )
    device, compute_type, reason = device_plan(settings)
    attempts = [(device, compute_type, reason)]
    if device == "cuda" and settings.get("allow_cpu_fallback", True):
        attempts.append(("cpu", "int8", "CUDA could not run on this machine; used CPU (int8)"))

    last_error: Exception | None = None
    for index, (attempt_device, attempt_compute, attempt_reason) in enumerate(attempts):
        progress(0, f"Loading the local Whisper model on {attempt_device}")
        try:
            model = load_model(model_path, attempt_device, attempt_compute)
        except SpeechModelLoadError as exc:
            if attempt_device == "cuda" and index + 1 < len(attempts):
                log(f"CUDA model load failed, retrying on CPU: {exc}")
                last_error = exc
                continue
            raise
        try:
            return _run_model(model, audio_path, cancelled, progress, settings,
                              attempt_device, attempt_compute, attempt_reason, model_path)
        except InterruptedError:
            raise
        except Exception as exc:
            if (attempt_device == "cuda" and index + 1 < len(attempts)
                    and _cuda_runtime_error(exc)):
                log(f"CUDA transcription failed, retrying on CPU: {type(exc).__name__}: {exc}")
                last_error = exc
                continue
            if isinstance(exc, SpeechError):
                raise
            raise SpeechModelLoadError(
                f"Local transcription failed on {attempt_device}: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            try:
                import gc

                del model
                gc.collect()
                if attempt_device == "cuda":
                    import torch

                    torch.cuda.empty_cache()
            except Exception:
                pass
    raise SpeechModelLoadError(f"Local transcription failed: {last_error}")


def transcribe_cached(source: str, audio_path: Path, cancelled: threading.Event,
                      progress: Callable[[int, str], None], settings: dict | None = None,
                      model_path: Path | None = None) -> dict:
    """Reuse a transcript for the same source, model and decoding configuration."""
    settings = settings or {}
    model_path = model_path or resolve_model_path(settings)
    if model_path is None:
        raise SpeechModelMissing(
            "No local Whisper model was found. Place faster-whisper-base.en under "
            ".models or set BREAD_WHISPER_MODEL to a local model directory."
        )
    device, compute_type, _ = device_plan(settings)
    cache_file = _cache_dir() / f"{cache_key(source, model_path, device, compute_type, settings)}.json"
    try:
        if cache_file.is_file():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(payload.get("segments"), list):
                progress(100, "Reused the cached local transcript")
                payload["cached"] = True
                return payload
    except (OSError, json.JSONDecodeError):
        pass

    result = transcribe(audio_path, cancelled, progress, settings, model_path)
    result["cached"] = False
    if result["segments"]:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(result), encoding="utf-8")
            temporary.replace(cache_file)
        except OSError as exc:
            log(f"Transcript cache write failed: {exc}")
    return result
