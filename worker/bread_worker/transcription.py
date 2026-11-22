from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable

from .protocol import log

REACTION_TERMS = (
    "oh my god", "no way", "let's go", "lets go", "what the", "holy", "wow", "insane", "crazy",
    "are you serious", "i can't believe", "that was", "get out",
)
_LOCAL_MODEL_NAMES = ("faster-whisper-base.en", "faster-whisper-small.en", "faster-whisper-base")


def _model_roots() -> list[Path]:
    """Directories that may contain a local `.models` folder.

    Packaged builds place the worker under a different prefix than the source
    checkout, so search both the current working directory and the worker's
    real location, walking up to the filesystem root. `BREAD_MODELS_DIR` points
    directly at a models folder for installed copies.
    """
    roots: list[Path] = []
    explicit = os.environ.get("BREAD_MODELS_DIR", "").strip()
    if explicit:
        roots.append(Path(explicit))
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        current = start
        while True:
            roots.append(current / ".models")
            if current.parent == current:
                break
            current = current.parent
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _local_models() -> list[Path]:
    return [root / name for root in _model_roots() for name in _LOCAL_MODEL_NAMES]


def _resolve_model_path() -> Path | None:
    explicit = os.environ.get("BREAD_WHISPER_MODEL", "").strip()
    if explicit:
        path = Path(explicit)
        return path if path.is_dir() else None
    for candidate in _local_models():
        if (candidate / "model.bin").is_file():
            return candidate
    return None


def available() -> bool:
    """True when a local Faster-Whisper model can be used without downloading anything."""
    return _resolve_model_path() is not None


def _cache_dir() -> Path:
    explicit = os.environ.get("BREAD_TRANSCRIPT_CACHE", "").strip()
    return Path(explicit) if explicit else Path(tempfile.gettempdir()) / "bread-transcripts"


def cache_key(path: str, model_path: Path) -> str:
    """Fingerprint the source and the model configuration for transcript reuse."""
    digest = hashlib.sha256()
    try:
        stat = Path(path).stat()
        digest.update(f"{Path(path).resolve()}|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8"))
    except OSError:
        digest.update(str(path).encode("utf-8"))
    digest.update(str(model_path.resolve()).encode("utf-8"))
    digest.update(b"beam=1|word_timestamps|condition_on_previous_text=false|device=cpu|int8")
    return digest.hexdigest()


def transcribe_cached(path: str, progress: Callable[[str], None]) -> tuple[list[dict], str | None]:
    """Transcribe once per source/model configuration, then reuse the result."""
    model_path = _resolve_model_path()
    if model_path is None:
        return transcribe(path, progress)
    cache_file = _cache_dir() / f"{cache_key(path, model_path)}.json"
    try:
        if cache_file.is_file():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            transcript = payload.get("transcript")
            if isinstance(transcript, list) and transcript:
                progress("Reused the cached local transcript")
                return transcript, None
    except (OSError, json.JSONDecodeError):
        pass
    transcript, notice = transcribe(path, progress)
    if transcript and not notice:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_file.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "engine": "faster-whisper",
                "model": str(model_path),
                "transcript": transcript,
            }), encoding="utf-8")
            temporary.replace(cache_file)
        except OSError:
            # A cache write failure must never fail the analysis.
            pass
    return transcript, notice


def transcribe(path: str, progress: Callable[[str], None]) -> tuple[list[dict], str | None]:
    explicit = os.environ.get("BREAD_WHISPER_MODEL", "").strip()
    model_path = _resolve_model_path()
    if model_path is None:
        if explicit:
            return [], "Transcription skipped: the configured local Whisper model directory was not found."
        return [], "Transcription skipped: set BREAD_WHISPER_MODEL to a local Faster-Whisper model directory."
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return [], "Transcription skipped: install the optional faster-whisper package to enable it."

    model = None
    try:
        progress("Loading the local transcription model")
        model = WhisperModel(str(model_path), device="cpu", compute_type="int8",
                             cpu_threads=max(1, min(4, os.cpu_count() or 1)),
                             num_workers=1, local_files_only=True)
        segments, info = model.transcribe(
            path, beam_size=1, vad_filter=False, word_timestamps=True,
            condition_on_previous_text=False,
        )
        transcript: list[dict] = []
        for index, segment in enumerate(segments, start=1):
            text = segment.text.strip()
            if not text:
                continue
            words = []
            for word in getattr(segment, "words", None) or []:
                value = str(getattr(word, "word", "")).strip()
                if not value:
                    continue
                words.append({
                    "start_seconds": float(word.start),
                    "end_seconds": float(word.end),
                    "word": value,
                })
            transcript.append({
                "start_seconds": float(segment.start),
                "end_seconds": float(segment.end),
                "text": text,
                "language": info.language,
                "words": words,
            })
            if index % 25 == 0:
                progress(f"Transcribed {index} speech segments")
        return transcript, None
    except Exception as exc:
        log(f"Local transcription failed: {type(exc).__name__}: {exc}")
        return [], f"Transcription skipped: local model processing failed ({type(exc).__name__})."
    finally:
        del model
