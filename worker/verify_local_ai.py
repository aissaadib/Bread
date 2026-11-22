"""Manual smoke check for Bread's optional local vision provider (Ollama).

This is not a unit test and is not collected by ``unittest discover``. It proves
that this machine can serve a vision model over HTTP and that Bread's own
OpenAI-compatible adapter accepts that model's replies.

    .venv\\Scripts\\python.exe worker\\verify_local_ai.py

Checks, in order:
  1. FFmpeg/FFprobe execute.
  2. Ollama answers ``/api/version`` and lists the configured model.
  3. ``/api/show`` reports the ``vision`` capability for that model.
  4. A real image gets a real answer from Ollama's native ``/api/chat``.
  5. The same image gets an answer through ``/v1/chat/completions`` with the
     payload shape Bread sends (data URL + JSON response format).
  6. Bread's ``OpenAICompatAdapter.probe_image`` and ``assess_frames`` pass.

Exit status is 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

WORKER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKER_DIR))

from bread_worker.providers.base import (  # noqa: E402
    IMAGE_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    ProviderProfile,
)
from bread_worker.providers.openai_compat import OpenAICompatAdapter  # noqa: E402

DEFAULT_BASE = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5vl:3b"
DEFAULT_IMAGE = ".runtime/reels-verify/frames/source-09s.png"
#: Ollama ignores the key, but Bread refuses a profile with no stored key.
PLACEHOLDER_KEY = "ollama-local"

_failures: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        _failures.append(name)


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data else {}
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def check_ffmpeg() -> None:
    for tool, flag in (("ffmpeg", "-version"), ("ffprobe", "-version")):
        path = shutil.which(tool)
        if not path:
            report(f"{tool} on PATH", False, "not found")
            continue
        result = subprocess.run([tool, flag], capture_output=True, text=True)
        first = (result.stdout or result.stderr).splitlines()[0] if result.returncode == 0 else ""
        report(f"{tool} on PATH", result.returncode == 0,
               f"{path} · {first}" if first else f"{path} exited {result.returncode}")


def sample_jpeg(image: Path) -> bytes:
    """Downscale to Bread's sampled-frame width and return JPEG bytes."""
    with tempfile.TemporaryDirectory(prefix="bread-local-ai-") as directory:
        target = Path(directory) / "frame.jpg"
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(image), "-vf", "scale=640:-2:flags=lanczos",
             "-frames:v", "1", "-q:v", "3", str(target)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg could not prepare the test frame: {result.stderr.strip()}")
        return target.read_bytes()


def check_ollama(base: str, model: str) -> None:
    try:
        version = http_json(f"{base}/api/version", timeout=10)
    except (urllib.error.URLError, OSError) as error:
        report("Ollama API responds", False, str(error))
        return
    report("Ollama API responds", True, f"version {version.get('version', '?')}")

    try:
        tags = http_json(f"{base}/api/tags", timeout=10)
    except (urllib.error.URLError, OSError) as error:
        report("Ollama model list", False, str(error))
        return
    names = [item.get("name") for item in tags.get("models", [])]
    report("Configured model is installed", model in names,
           f"{model} · installed: {', '.join(n for n in names if n) or 'none'}")

    try:
        shown = http_json(f"{base}/api/show", {"model": model}, timeout=30)
    except (urllib.error.URLError, OSError) as error:
        report("Model reports vision capability", False, str(error))
        return
    capabilities = shown.get("capabilities") or []
    report("Model reports vision capability", "vision" in capabilities,
           f"capabilities={capabilities}")


def check_native_chat(base: str, model: str, jpeg: bytes) -> None:
    payload = {
        "model": model,
        "stream": False,
        "messages": [{
            "role": "user",
            "content": ("Describe this image in one short sentence. "
                        "What is the main colour of the largest object?"),
            "images": [base64.b64encode(jpeg).decode("ascii")],
        }],
        "options": {"temperature": 0.1},
    }
    try:
        result = http_json(f"{base}/api/chat", payload)
        content = (result.get("message") or {}).get("content", "").strip()
        report("Native /api/chat sees the image", bool(content),
               content.splitlines()[0][:160] if content else "empty reply")
    except (urllib.error.URLError, OSError, ValueError) as error:
        report("Native /api/chat sees the image", False, str(error))


def check_openai_compat(base: str, model: str, jpeg: bytes) -> None:
    """The exact request shape Bread's custom adapter posts."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Reply with a single JSON object only."},
            {"role": "user", "content": [
                {"type": "text", "text": 'Reply with {"ok": true, "dominant_color": "<colour>"}.'},
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                }},
            ]},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    try:
        result = http_json(f"{base}/v1/chat/completions", payload)
        content = (((result.get("choices") or [{}])[0].get("message") or {})
                   .get("content") or "").strip()
        report("OpenAI-compatible /v1 sees the image", bool(content),
               content.replace("\n", " ")[:160] if content else "empty reply")
    except (urllib.error.URLError, OSError, ValueError) as error:
        report("OpenAI-compatible /v1 sees the image", False, str(error))


def check_bread_adapter(base: str, model: str, jpeg: bytes) -> None:
    profile = ProviderProfile(
        id="local-ollama",
        name="Ollama (local)",
        kind="custom",
        base_url=f"{base}/v1",
        model=model,
        protocol="chat_completions",
        capabilities=[TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
        max_images=3,
        timeout_seconds=180.0,
        max_retries=1,
        temperature=0.2,
    )
    adapter = OpenAICompatAdapter(profile, PLACEHOLDER_KEY)
    for probe, call in (("text", adapter.probe_text), ("image", adapter.probe_image)):
        try:
            result = call()
            report(f"Bread adapter {probe} probe", bool(result.get("ok")),
                   f"{result.get('latencyMs')} ms · {result.get('message')}")
        except Exception as error:  # noqa: BLE001 - report the adapter's own error
            report(f"Bread adapter {probe} probe", False, f"{type(error).__name__}: {error}")

    frame = {
        "timestampMs": 0,
        "mime": "image/jpeg",
        "data": base64.b64encode(jpeg).decode("ascii"),
        "width": 640,
        "height": 360,
    }
    prompt = (
        "You are reviewing one still frame from a gameplay recording.\n"
        'Reply with JSON: {"is_highlight": bool, "event_type": string, '
        '"interest_score": 0-100, "peak_offset_seconds": number, '
        '"reason": string, "mostly_menu": bool}.'
    )
    try:
        raw = adapter.assess_frames([frame], prompt)
        parsed = json.loads(raw)
        report("Bread adapter structured assessment",
               isinstance(parsed, dict) and "is_highlight" in parsed,
               raw.replace("\n", " ")[:200])
    except Exception as error:  # noqa: BLE001
        report("Bread adapter structured assessment", False,
               f"{type(error).__name__}: {error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    image = Path(args.image)

    print(f"Python {sys.version.split()[0]} · {sys.executable}")
    print(f"Ollama {base} · model {args.model} · image {image}\n")

    check_ffmpeg()
    if not image.is_file():
        report("Test image exists", False, str(image))
        jpeg = None
    else:
        try:
            jpeg = sample_jpeg(image)
            report("Test image prepared", True, f"{len(jpeg) // 1024} KiB JPEG from {image.name}")
        except RuntimeError as error:
            jpeg = None
            report("Test image prepared", False, str(error))

    check_ollama(base, args.model)
    if jpeg is not None:
        check_native_chat(base, args.model, jpeg)
        check_openai_compat(base, args.model, jpeg)
        check_bread_adapter(base, args.model, jpeg)

    print()
    if _failures:
        print(f"{len(_failures)} check(s) failed: {', '.join(_failures)}")
        return 1
    print("All local AI checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
