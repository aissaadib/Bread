"""Google Gemini adapter — the existing native integration, unchanged in spirit.

Gemini keeps Bread's only *native video* path: a short MP4 segment is uploaded
through the Files API, processed with ``generateContent`` and a JSON response
schema, then deleted. Text and image inputs use the same endpoint with different
parts.
"""

from __future__ import annotations

import base64
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from ..gemini import GeminiClient, GeminiError
from .base import (
    IMAGE_INPUT,
    NATIVE_VIDEO_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    ProviderAdapter,
    ProviderError,
    ProviderProfile,
    Transport,
    UnsupportedCapabilityError,
)
from .openai_compat import PROBE_IMAGE_PNG

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash",
                 "gemini-2.5-flash"]

GEMINI_CAPABILITIES = [TEXT_INPUT, IMAGE_INPUT, NATIVE_VIDEO_INPUT, STRUCTURED_JSON]


class GeminiAdapter(ProviderAdapter):
    kind = "gemini"
    label = "Google Gemini"

    def __init__(self, profile: ProviderProfile, api_key: str, *,
                 transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        super().__init__(profile, api_key, transport=transport, sleep=sleep)
        if not profile.capabilities:
            profile.capabilities = list(GEMINI_CAPABILITIES)
        self.client = GeminiClient(
            api_key,
            profile.model or "gemini-3.8-flash",
            base_url=profile.base_url or "https://generativelanguage.googleapis.com",
            timeout_seconds=profile.timeout_seconds,
            max_retries=profile.max_retries,
            transport=transport,
            sleep=sleep,
        )
        self.model = self.client.model

    def declared_capabilities(self) -> list[str]:
        return list(GEMINI_CAPABILITIES)

    # ----------------------------------------------------------------- probes
    def probe_text(self) -> dict[str, Any]:
        started = time.monotonic()
        raw = self.client.generate([{"text": (
            "This is a connection test for Bread. Reply with the JSON object "
            '{"ok": true, "provider": "ready"} and nothing else.'
        )}], temperature=0.0, schema=False)
        data = _require_ok_json(raw, "Gemini")
        return {
            "ok": True,
            "latencyMs": int((time.monotonic() - started) * 1000),
            "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
            "message": f"Text generation succeeded with {self.model}.",
        }

    def probe_image(self) -> dict[str, Any]:
        started = time.monotonic()
        raw = self.client.generate([
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": base64.b64encode(PROBE_IMAGE_PNG).decode("ascii"),
                }
            },
            {"text": (
                "This is a vision test for Bread. Look at the attached image and reply "
                'with the JSON object {"ok": true, "dominant_color": "<colour>"}.'
            )},
        ], temperature=0.0, schema=False)
        data = _require_ok_json(raw, "Gemini")
        return {
            "ok": True,
            "latencyMs": int((time.monotonic() - started) * 1000),
            "capabilities": [IMAGE_INPUT, STRUCTURED_JSON],
            "message": ("Image input accepted"
                        + (f" (dominant colour: {data['dominant_color']})"
                           if data.get("dominant_color") else "") + "."),
        }

    def probe_video(self) -> dict[str, Any]:
        """Upload a tiny synthetic clip; proves the native video path end to end."""
        started = time.monotonic()
        temporary = Path(tempfile.gettempdir()) / f"bread-video-probe-{id(self)}.mp4"
        try:
            _synthetic_clip(temporary)
            info = self.client.upload_file(str(temporary), "video/mp4", "bread-probe.mp4")
            name = info.get("name", "")
            info = self.client.wait_until_active(info)
            uri = info.get("uri") or name
            if not uri:
                raise ProviderError("Gemini did not return a usable file reference.",
                                    code="upload_failed")
            raw = self.client.generate([
                {"file_data": {"mime_type": "video/mp4", "file_uri": uri}},
                {"text": (
                    "This is a video-input test for Bread. Reply with the JSON object "
                    '{"ok": true, "described": "<one short sentence>"}.'
                )},
            ], temperature=0.0, schema=False)
            _require_ok_json(raw, "Gemini")
        except GeminiError as error:
            raise ProviderError(str(error), code=error.code, status=error.status,
                                retryable=error.retryable) from error
        finally:
            name = locals().get("name") or ""
            if name:
                self.client.delete_file(name)
            temporary.unlink(missing_ok=True)
        return {
            "ok": True,
            "latencyMs": int((time.monotonic() - started) * 1000),
            "capabilities": [NATIVE_VIDEO_INPUT, STRUCTURED_JSON],
            "message": "Native video upload and analysis succeeded.",
        }

    def list_models(self) -> list[str]:
        try:
            return self.client.list_models()
        except GeminiError as error:
            raise ProviderError(str(error), code=error.code, status=error.status) from error

    # ------------------------------------------------------------- assessment
    def assess_text(self, prompt: str) -> str:
        try:
            return self.client.generate([{"text": prompt}])
        except GeminiError as error:
            raise _normalized(error) from error

    def assess_frames(self, frames: list[dict[str, Any]], prompt: str) -> str:
        parts: list[dict[str, Any]] = []
        for frame in frames:
            parts.append({
                "inline_data": {
                    "mime_type": frame.get("mime", "image/jpeg"),
                    "data": frame["data"],
                }
            })
        parts.append({"text": prompt})
        try:
            return self.client.generate(parts)
        except GeminiError as error:
            raise _normalized(error) from error

    def assess_video(self, segment_path: str, prompt: str) -> str:
        remote = ""
        try:
            info = self.client.upload_file(segment_path, "video/mp4", "bread-window.mp4")
            remote = info.get("name", "")
            info = self.client.wait_until_active(info)
            uri = info.get("uri") or remote
            if not uri:
                raise ProviderError("Gemini did not return a usable file reference.",
                                    code="upload_failed")
            return self.client.generate([
                {"file_data": {"mime_type": "video/mp4", "file_uri": uri}},
                {"text": prompt},
            ])
        except GeminiError as error:
            raise _normalized(error) from error
        finally:
            if remote:
                self.client.delete_file(remote)

    def with_model(self, model: str) -> "GeminiAdapter":
        profile = ProviderProfile(**{**self.profile.__dict__, "model": model})
        return GeminiAdapter(profile, self._api_key, sleep=self._sleep)

    def declared_for_model(self, model: str) -> list[str]:
        return list(GEMINI_CAPABILITIES)


def _normalized(error: GeminiError) -> ProviderError:
    if isinstance(error, ProviderError):
        return error
    return ProviderError(str(error), code=error.code, status=error.status,
                         retryable=error.retryable)


def _require_ok_json(raw: str, provider: str) -> dict[str, Any]:
    import json

    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    try:
        data = json.loads(text.strip())
    except json.JSONDecodeError as error:
        raise ProviderError(
            f"{provider} answered the test but not with JSON: {raw[:120]}",
            code="invalid_response",
        ) from error
    if not isinstance(data, dict) or data.get("ok") is not True:
        raise ProviderError(
            f"{provider} answered the test without confirming the request.",
            code="invalid_response",
        )
    return data


def _synthetic_clip(destination: Path) -> None:
    """A two-second, silent test clip. Local only; nothing else is uploaded."""
    import subprocess

    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-f", "mp4", str(destination)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0 or not destination.is_file():
        raise UnsupportedCapabilityError(
            "The native video test needs FFmpeg to build a local test clip. "
            "Install FFmpeg or test native video later."
        )
