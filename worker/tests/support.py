"""Real media fixtures for the ClipsAI pipeline tests.

Speech is synthesized by Windows SAPI, so transcription tests run against real
audio instead of fabricated transcripts. No network access is required.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / ".test-output" / "clipsai"


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def whisper_model_available() -> bool:
    sys.path.insert(0, str(ROOT / "worker"))
    from bread_worker import speech

    return speech.transcription_available({"model": "base.en"})


def embedding_model_available() -> bool:
    sys.path.insert(0, str(ROOT / "worker"))
    from bread_worker import embeddings

    try:
        embeddings.resolve_model(None)
        return True
    except Exception:
        return False


def synthesize_speech(destination: Path, text: str) -> bool:
    """Render ``text`` to a WAV with the Windows speech synthesizer."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{destination.as_posix()}'); "
        f"$s.Speak('{text.replace(chr(39), chr(39) * 2)}'); $s.Dispose()"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=180, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and destination.is_file() and destination.stat().st_size > 1000


def build_recording(wav: Path, destination: Path, seconds: float | None = None,
                    width: int = 320, height: int = 180, fps: int = 15) -> Path:
    """Wrap a WAV in a small video so FFprobe/analysis sees a real recording."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps}",
        "-i", str(wav),
    ]
    if seconds is not None:
        command += ["-t", str(seconds)]
    command += [
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(destination),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return destination


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def mix_noise(source: Path, destination: Path, noise_volume: float = 0.05) -> Path:
    """Add steady background noise to prove transcription survives it."""
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.5",
        "-filter_complex",
        f"[1:a]volume={noise_volume}[noise];[0:a][noise]amix=inputs=2:duration=first:dropout_transition=0[a]",
        "-map", "[a]", "-c:a", "pcm_s16le", str(destination),
    ]
    subprocess.run(command, check=True, capture_output=True)
    if destination.stat().st_size <= 44:
        raise RuntimeError("noise mixing produced an empty recording")
    return destination


def long_speech_text(minutes: float = 2.5) -> str:
    """Repeat three distinct topics so TextTiling has real boundaries to find."""
    topics = [
        "Welcome back everyone, today we are playing ranked Rocket League and the plan is simple. "
        "We rotate early, we keep possession, and we do not chase the ball into the corner. ",
        "Now I want to talk about the graphics settings for this map. "
        "Shadows are on medium, the frame rate is locked, and the driver version is stable. ",
        "Later we are making pasta for dinner. The sauce needs garlic, tomatoes, olive oil and salt. "
        "Let it simmer slowly while the water boils and the pasta cooks. ",
    ]
    repeats = max(1, int(minutes * 60 / 45))
    return " ".join(topics * repeats)


def build_silent_video(destination: Path, seconds: float = 4.0) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", f"color=c=black:s=160x90:r=10:d={seconds}", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(destination),
    ], check=True, capture_output=True)
    return destination


def build_silent_audio_video(destination: Path, seconds: float = 4.0) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s=160x90:r=10:d={seconds}",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(destination),
    ], check=True, capture_output=True)
    return destination
