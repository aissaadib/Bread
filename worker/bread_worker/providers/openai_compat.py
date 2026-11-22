"""OpenAI-compatible Chat Completions adapter (Groq and custom endpoints).

Only documented, widely implemented pieces are used: ``POST /chat/completions``
with bearer authentication, ``GET /models`` for discovery, and an optional
compatible ``POST /responses`` when the user explicitly selects that protocol.
Nothing is assumed about a custom endpoint beyond the protocol: capabilities
still have to pass their own probe before Bread advertises them.
"""

from __future__ import annotations

import base64
import json
import socket
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Callable

from .base import (
    IMAGE_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    AuthError,
    ModelUnavailableError,
    NetworkError,
    ProviderAdapter,
    ProviderError,
    ProviderProfile,
    RateLimitedError,
    RETRYABLE_STATUS,
    Transport,
    UnsupportedCapabilityError,
    classify_status,
    retry_after_seconds,
    safe_error_text,
)

JSON_ONLY_INSTRUCTION = (
    "Reply with a single JSON object only. Do not wrap it in prose or markdown fences."
)


def _urllib_transport(method: str, url: str, headers: dict[str, str],
                      body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as error:
        try:
            payload = error.read()
        except OSError:
            payload = b""
        return error.code, dict(error.headers.items()) if error.headers else {}, payload
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as error:
        raise NetworkError(f"Network error contacting the provider: {error}") from error


def _png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Build a tiny solid-colour PNG without any third-party image library."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return (len(data).to_bytes(4, "big") + payload
                + zlib.crc32(payload).to_bytes(4, "big"))

    header = b"\x89PNG\r\n\x1a\n"
    ihdr = (width.to_bytes(4, "big") + height.to_bytes(4, "big")
            + bytes([8, 2, 0, 0, 0]))
    row = b"\x00" + bytes(rgb) * width
    return (header + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(row * height, 9))
            + chunk(b"IEND", b""))


#: A small, unmistakable synthetic image for vision probes.
PROBE_IMAGE_PNG = _png(48, 48, (242, 181, 68))


class OpenAICompatAdapter(ProviderAdapter):
    kind = "custom"
    label = "OpenAI-compatible API"

    def __init__(self, profile: ProviderProfile, api_key: str, *,
                 transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        super().__init__(profile, api_key, transport=transport, sleep=sleep)
        self.base_url = (profile.base_url or "").rstrip("/")
        if not self.base_url:
            raise ProviderError("This provider needs a base URL such as "
                                "https://api.example.com/v1.", code="bad_config")
        if not self.model:
            raise ProviderError("Choose or enter a model ID for this provider.",
                                code="bad_config")
        self.protocol = profile.protocol if profile.protocol in (
            "chat_completions", "responses") else "chat_completions"
        self._transport = transport or (
            lambda method, url, headers, body: _urllib_transport(
                method, url, headers, body, profile.timeout_seconds))

    # ------------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None,
                 *, retry_on_429: bool = True, timeout: float | None = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        # A keyless local endpoint must receive no Authorization header at all:
        # an invented placeholder would look like a credential Bread made up.
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if data:
            headers["Content-Type"] = "application/json"
        url = f"{self.base_url}{path}"
        delay = 1.5
        for attempt in range(self.profile.max_retries + 1):
            try:
                status, response_headers, body = self._transport(method, url, headers, data)
            except ProviderError as error:
                if attempt >= self.profile.max_retries:
                    raise
                self._sleep(delay)
                delay = min(20.0, delay * 2)
                continue

            if status < 300:
                if not body:
                    return {}
                try:
                    return json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise ProviderError(
                        f"{self.display_name} returned a response that was not JSON.",
                        code="invalid_response",
                    ) from error

            detail = safe_error_text(body, self._api_key)
            if status == 429 and retry_on_429 and attempt < self.profile.max_retries:
                wait = retry_after_seconds(response_headers)
                self._sleep(wait if wait is not None else delay)
                delay = min(20.0, delay * 2)
                continue
            error = classify_status(self.display_name, status, detail, self.model,
                                    response_headers)
            if (status in RETRYABLE_STATUS and error.retryable
                    and attempt < self.profile.max_retries):
                self._sleep(delay)
                delay = min(20.0, delay * 2)
                continue
            raise error
        raise ProviderError(f"{self.display_name} request failed.", code="provider_error")

    # --------------------------------------------------------------- helpers
    def _messages(self, prompt: str, frames: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not frames:
            return [{"role": "user", "content": prompt}]
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for frame in frames:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{frame.get('mime', 'image/jpeg')};base64,"
                           f"{frame['data']}",
                },
            })
        return [{"role": "user", "content": content}]

    def _chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
              json_mode: bool = True) -> str:
        target = (model or self.model).strip()
        if not target:
            raise ProviderError("No model ID is configured for this provider.",
                                code="bad_config")
        if self.protocol == "responses":
            return self._responses(messages, model=target)
        payload: dict[str, Any] = {
            "model": target,
            "messages": [
                {"role": "system", "content": JSON_ONLY_INSTRUCTION},
                *messages,
            ],
            "temperature": self.profile.temperature,
            "max_tokens": 900,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._request("POST", "/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            detail = (data.get("error") or {}).get("message") if isinstance(
                data.get("error"), dict) else None
            raise ProviderError(
                f"{self.display_name} returned no completion"
                f"{f': {detail}' if detail else ''}.",
                code="empty_response",
            )
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content
                              if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            finish = choices[0].get("finish_reason") or "unknown"
            raise ProviderError(
                f"{self.display_name} returned an empty completion (finish: {finish}).",
                code="empty_response",
            )
        return content.strip()

    def _responses(self, messages: list[dict[str, Any]], *, model: str) -> str:
        """A best-effort compatible Responses API call (opt-in, not universal)."""
        payload = {
            "model": model,
            "input": messages,
            "temperature": self.profile.temperature,
            "text": {"format": {"type": "json_object"}},
        }
        data = self._request("POST", "/responses", payload)
        if data.get("output_text"):
            return str(data["output_text"]).strip()
        collected: list[str] = []
        for item in data.get("output") or []:
            for part in (item.get("content") or []):
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    collected.append(str(part.get("text") or ""))
        text = "".join(collected).strip()
        if not text:
            raise ProviderError(
                f"{self.display_name} returned no text from the Responses API.",
                code="empty_response",
            )
        return text

    # ----------------------------------------------------------------- probes
    def probe_text(self) -> dict[str, Any]:
        started = time.monotonic()
        raw = self._chat([{
            "role": "user",
            "content": (
                "This is a connection test for Bread. Reply with the JSON object "
                '{"ok": true, "provider": "ready"} and nothing else.'
            ),
        }])
        _require_ok_json(raw, self.display_name)
        return {
            "ok": True,
            "latencyMs": int((time.monotonic() - started) * 1000),
            "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
            "message": f"Text generation succeeded with {self.model}.",
        }

    def probe_image(self) -> dict[str, Any]:
        if IMAGE_INPUT not in self.profile.capabilities:
            raise UnsupportedCapabilityError(
                f"{self.display_name} ({self.model}) is not configured for image input. "
                "Bread will not claim vision support for this model."
            )
        started = time.monotonic()
        frames = [{
            "timestampMs": 0,
            "mime": "image/png",
            "data": base64.b64encode(PROBE_IMAGE_PNG).decode("ascii"),
            "width": 48,
            "height": 48,
        }]
        raw = self._chat(self._messages(
            "This is a vision test for Bread. Look at the single attached image and "
            'reply with the JSON object {"ok": true, "dominant_color": "<colour>"} '
            "and nothing else.",
            frames,
        ))
        data = _require_ok_json(raw, self.display_name)
        colour = data.get("dominant_color")
        detail = f" (it reported {colour})" if isinstance(colour, str) and colour else ""
        return {
            "ok": True,
            "latencyMs": int((time.monotonic() - started) * 1000),
            "capabilities": [IMAGE_INPUT, STRUCTURED_JSON],
            "message": f"Image input accepted by {self.model}{detail}.",
        }

    def probe_video(self) -> dict[str, Any]:
        raise UnsupportedCapabilityError(
            f"{self.display_name} does not document native video input. "
            "Use sampled frames instead."
        )

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ProviderError(
                f"{self.display_name} did not return a model list. Enter the model ID manually.",
                code="models_unsupported",
            )
        models = sorted({
            str(item.get("id")).strip()
            for item in items
            if isinstance(item, dict) and item.get("id")
        })
        if not models:
            raise ProviderError(
                f"{self.display_name} returned an empty model list.",
                code="models_unsupported",
            )
        return models

    # ------------------------------------------------------------- assessment
    def assess_text(self, prompt: str) -> str:
        if TEXT_INPUT not in self.profile.capabilities:
            raise UnsupportedCapabilityError(
                f"{self.display_name} is not configured for text input."
            )
        return self._chat([{"role": "user", "content": prompt}])

    def assess_frames(self, frames: list[dict[str, Any]], prompt: str) -> str:
        if IMAGE_INPUT not in self.profile.capabilities:
            raise UnsupportedCapabilityError(
                f"{self.display_name} is not configured for image input."
            )
        limit = max(1, self.profile.max_images)
        if len(frames) > limit:
            raise ProviderError(
                f"{self.display_name} accepts at most {limit} images per request.",
                code="image_limit",
            )
        return self._chat(self._messages(prompt, frames))


def _require_ok_json(raw: str, provider: str) -> dict[str, Any]:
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
