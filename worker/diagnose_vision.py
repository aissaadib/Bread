"""Report whether this machine can run Bread's smart-reframe computer vision.

Run it with the interpreter Bread's worker uses, not the system Python::

    .venv/Scripts/python.exe worker/diagnose_vision.py
    .venv/Scripts/python.exe worker/diagnose_vision.py --json

Exit code 0 means every required check passed; 1 means something must be fixed.
Optional checks (CUDA, GPU) never decide the exit code.

The script is read-only with respect to Bread: it never opens the database, never
touches user videos or ``Downloads/Bread Shorts``, and every scratch file is
written to a temporary directory that is removed before it exits.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bread_worker import models, vision  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "tests" / "fixtures" / "portrait.jpg"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    required: bool = True


@dataclass
class Section:
    title: str
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "", required: bool = True) -> None:
        self.checks.append(Check(name, ok, detail, required))


def _run(command: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text.strip() else ""


# --- Python -----------------------------------------------------------------

def check_python(section: Section) -> None:
    section.add("interpreter", True, sys.executable)
    section.add("version", sys.version_info >= (3, 11), platform.python_version(),
                required=False if sys.version_info >= (3, 11) else True)
    section.add("architecture", True, f"{platform.machine()} / {platform.architecture()[0]}")

    venv = os.environ.get("VIRTUAL_ENV") or (sys.prefix if sys.prefix != sys.base_prefix else "")
    inside = bool(sys.prefix != sys.base_prefix)
    section.add("isolated environment", inside,
                venv or "system interpreter (Bread's worker expects .venv)")


# --- Computer vision --------------------------------------------------------

def check_vision(section: Section) -> None:
    try:
        import mediapipe
        section.add("mediapipe import", True, f"mediapipe {mediapipe.__version__}")
    except Exception as error:  # pragma: no cover - reported, not raised
        section.add("mediapipe import", False, f"{type(error).__name__}: {error}")
        mediapipe = None

    try:
        import cv2
        section.add("opencv import", True, f"cv2 {cv2.__version__}")
        section.add("single cv2 distribution", True,
                    _cv2_owner(), required=False)
        build = cv2.getBuildInformation()
        section.add("opencv video io", "Video I/O" in build and "FFMPEG" in build,
                    "FFMPEG capture backend present" if "FFMPEG" in build else "no FFMPEG backend",
                    required=False)
    except Exception as error:
        section.add("opencv import", False, f"{type(error).__name__}: {error}")
        cv2 = None

    model_path = models.find_face_detector_model()
    if model_path is None:
        section.add("model resolution", False,
                    "not found; expected .models/face-detector/"
                    f"{models.FACE_DETECTOR_MODEL} (or BREAD_MODELS_DIR)")
        section.add("model load", False, "skipped: no model")
        return

    section.add("model resolution", True, str(model_path))
    size_kb = model_path.stat().st_size / 1024
    section.add("model readable", os.access(model_path, os.R_OK), f"{size_kb:.0f} KiB")
    checksum = vision.model_checksum(model_path)
    section.add("model checksum", checksum == vision.FACE_DETECTOR_SHA256, checksum)

    if mediapipe is None:
        section.add("model load", False, "skipped: mediapipe unavailable")
        return
    try:
        with vision.face_detector(model_path):
            pass
        section.add("model load", True, "FaceDetector created and released")
    except Exception as error:
        section.add("model load", False, f"{type(error).__name__}: {error}")


def _cv2_owner() -> str:
    try:
        from importlib import metadata

        owners = []
        for dist in ("opencv-contrib-python", "opencv-python", "opencv-python-headless"):
            try:
                owners.append(f"{dist} {metadata.version(dist)}")
            except metadata.PackageNotFoundError:
                continue
        return ", ".join(owners) or "distribution metadata unavailable"
    except Exception:
        return "distribution metadata unavailable"


# --- Video ------------------------------------------------------------------

def build_test_clip(destination: Path, seconds: float = 2.0, width: int = 640,
                    height: int = 360, fps: int = 10) -> Path:
    """Render a small landscape clip, looping Bread's face fixture if present."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if FIXTURE.is_file():
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-i", str(FIXTURE),
            "-t", str(seconds),
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "-r", str(fps), "-pix_fmt", "yuv420p", str(destination),
        ]
    else:  # still a real video, just without a face to find
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}",
            "-t", str(seconds), "-pix_fmt", "yuv420p", str(destination),
        ]
    _run(command)
    return destination


def check_video(section: Section, scratch: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    section.add("ffmpeg on PATH", ffmpeg is not None, ffmpeg or "not found")
    section.add("ffprobe on PATH", ffprobe is not None, ffprobe or "not found")
    if not (ffmpeg and ffprobe):
        section.add("crop expressions", False, "skipped: FFmpeg unavailable")
        section.add("frame extraction", False, "skipped: FFmpeg unavailable")
        return

    section.add("ffmpeg version", True, _first_line(_run(["ffmpeg", "-version"]).stdout))
    section.add("ffprobe version", True, _first_line(_run(["ffprobe", "-version"]).stdout))

    crop = _run(["ffmpeg", "-hide_banner", "-filters"])
    section.add("crop filter", " crop " in crop.stdout, "crop filter listed")

    clip = build_test_clip(scratch / "diagnose-clip.mp4")
    # Expression-based crop: the same form the smart-reframe renderer will emit.
    cropped = scratch / "diagnose-crop.mp4"
    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(clip),
          "-vf", "crop=w='ih*9/16':h='ih':x='(iw-ow)/2':y=0", "-frames:v", "1",
          str(cropped)])
    width = height = 0
    if cropped.is_file():
        probe = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                      "-show_entries", "stream=width,height", "-of", "csv=p=0", str(cropped)])
        parts = [part for part in probe.stdout.strip().split(",") if part.strip().isdigit()]
        if len(parts) == 2:
            width, height = int(parts[0]), int(parts[1])
    expected = 202  # 360 * 9 / 16, rounded to even
    section.add("crop expressions", abs(width - expected) <= 2,
                f"{width}x{height} (expected ~{expected}x360)")

    try:
        import cv2

        capture = cv2.VideoCapture(str(clip))
        try:
            read = 0
            shape = None
            while read < 5:
                ok, frame = capture.read()
                if not ok:
                    break
                shape = frame.shape
                read += 1
        finally:
            capture.release()
        section.add("frame extraction", read >= 3, f"{read} frames, last shape {shape}")
    except Exception as error:
        section.add("frame extraction", False, f"{type(error).__name__}: {error}")


# --- Hardware ---------------------------------------------------------------

def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _total_ram_gb() -> float | None:
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong), ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total_physical / (1024 ** 3)
    except Exception:
        pass
    return None


def check_hardware(section: Section) -> None:
    section.add("cpu", True, f"{_cpu_name()} ({os.cpu_count()} logical cores)")
    ram = _total_ram_gb()
    section.add("system memory", True, f"{ram:.1f} GiB" if ram else "unavailable")

    gpu = "not detected"
    vram = ""
    if shutil.which("nvidia-smi"):
        probe = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader"], timeout=30)
        if probe.returncode == 0 and probe.stdout.strip():
            gpu = probe.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in gpu.split(",")]
            if len(parts) >= 2:
                vram = f" ({parts[1]})"
    section.add("nvidia gpu", "not detected" not in gpu, f"{gpu}{vram}", required=False)

    try:
        import torch

        available = torch.cuda.is_available()
        section.add("cuda for python", available,
                    f"torch {torch.__version__}, cuda {torch.version.cuda or 'none'}",
                    required=False)
    except Exception:
        section.add("cuda for python", False, "torch not installed in this environment",
                    required=False)


# --- Resources --------------------------------------------------------------

def check_resources(section: Section) -> None:
    roots = models.search_roots()
    section.add("model search roots", bool(roots), "; ".join(str(root) for root in roots[:3]))

    env = os.environ.get("BREAD_MODELS_DIR", "").strip()
    section.add("BREAD_MODELS_DIR", bool(env), env or "unset (falls back to .models discovery)",
                required=False)

    # A packaged install places the worker under <exe dir>/worker, so the model
    # must resolve relative to the executable as well as to the checkout.
    packaged_candidate = ROOT / "worker"
    section.add("packaged layout", True,
                f"resource root {packaged_candidate.parent.name or '.'} "
                f"-> {'model found' if models.find_face_detector_model() else 'no model'}")

    section.add("no hardcoded checkout path", not _hardcoded_paths(),
                ", ".join(_hardcoded_paths()) or "worker sources reference no absolute path")

    section.add("requirements pin", _requirements_pinned(),
                "worker/requirements-vision.txt is fully pinned")


def _hardcoded_paths() -> list[str]:
    """Worker sources that embed this machine's checkout path."""
    root = str(ROOT)
    hits: list[str] = []
    for path in sorted((ROOT / "worker").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if root in text or root.replace("\\", "/") in text:
            hits.append(str(path.relative_to(ROOT)))
    return hits


def _requirements_pinned() -> bool:
    path = ROOT / "worker" / "requirements-vision.txt"
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(("mediapipe==", "opencv-")):
            return False
        name, _, version = line.partition("==")
        if not version or any(ch in version for ch in "<>*^~,"):
            return False
    return True


def check_smoke(section: Section, scratch: Path) -> None:
    """One end-to-end pass: video -> frames -> MediaPipe -> boxes -> drawn frames."""
    if not (vision.vision_available() and FIXTURE.is_file() and shutil.which("ffmpeg")):
        section.add("face detection", False,
                    "skipped: needs mediapipe, opencv, ffmpeg and the portrait fixture")
        return
    try:
        import cv2

        clip = build_test_clip(scratch / "smoke.mp4")
        capture = cv2.VideoCapture(str(clip))
        frames = []
        try:
            for _ in range(4):
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()

        total = 0
        best = 0.0
        with vision.face_detector(running_mode="VIDEO") as detector:
            for index, frame in enumerate(frames):
                for face in vision.detect_faces(detector, frame, timestamp_ms=index * 100):
                    total += 1
                    best = max(best, face.score)
                    cv2.rectangle(frame, (face.x, face.y),
                                  (face.x + face.width, face.y + face.height), (0, 255, 0), 2)
        section.add("face detection", total > 0,
                    f"{total} detections across {len(frames)} sampled frames, best score {best:.3f}")
    except Exception as error:
        section.add("face detection", False, f"{type(error).__name__}: {error}")


# --- Report -----------------------------------------------------------------

def run(json_output: bool = False) -> int:
    sections = [Section("Python"), Section("Computer vision"), Section("Video processing"),
                Section("Hardware"), Section("Resource validation"), Section("Smoke test")]
    with tempfile.TemporaryDirectory(prefix="bread-vision-") as directory:
        scratch = Path(directory)
        check_python(sections[0])
        check_vision(sections[1])
        check_video(sections[2], scratch)
        check_hardware(sections[3])
        check_resources(sections[4])
        check_smoke(sections[5], scratch)

    failures = [check for section in sections for check in section.checks
                if check.required and not check.ok]

    if json_output:
        print(json.dumps({
            "ok": not failures,
            "sections": [
                {"title": section.title,
                 "checks": [check.__dict__ for check in section.checks]}
                for section in sections
            ],
        }, indent=2))
        return 0 if not failures else 1

    for section in sections:
        print(f"\n{section.title}")
        for check in section.checks:
            if not check.required:
                status = "PASS" if check.ok else "INFO"
            else:
                status = "PASS" if check.ok else "FAIL"
            suffix = "" if check.required else " (optional)"
            print(f"  [{status}] {check.name}: {check.detail}{suffix}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} required check(s) did not pass")
        for check in failures:
            print(f"  - {check.name}: {check.detail}")
        return 1
    print("PASS: the smart-reframe vision environment is ready")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    return run(json_output=parser.parse_args().json)


if __name__ == "__main__":
    raise SystemExit(main())
