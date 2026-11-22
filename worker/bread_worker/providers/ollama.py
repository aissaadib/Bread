"""Local Ollama adapter.

Ollama is an OpenAI-compatible Chat Completions server on this machine, so the
shared adapter does the inference work. What it adds is what a *local* provider
needs and a cloud one does not:

* **Keyless access.** Ollama authenticates nobody. ``ProviderProfile.requires_key``
  is false for a loopback URL, so an empty key is valid and no Authorization
  header is sent.
* **Capability detection from the server.** ``/api/show`` reports whether the
  installed model carries a vision tower. A text model such as
  ``deepseek-coder:6.7b`` is never advertised as seeing frames, however the
  profile is configured.
* **Honest failures.** A stopped server, an unknown model and a slow model
  produce distinct errors, and none of them are retried forever.

Nothing here talks to a cloud service, and nothing falls back to one.
"""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .base import (
    IMAGE_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    LocalServiceUnavailableError,
    ModelUnavailableError,
    NetworkError,
    ProviderError,
    ProviderProfile,
    UnsupportedCapabilityError,
)
from .openai_compat import JSON_ONLY_INSTRUCTION, OpenAICompatAdapter, _require_ok_json

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_NATIVE_URL = "http://127.0.0.1:11434"

#: Ollama's OpenAI-compatible endpoint fixes the context at its default 4096
#: tokens and ignores ``options.num_ctx``, which is too small for several frames.
#: The native API takes the real size; 6144 fits four 640 px frames plus the
#: prompt while staying inside a 4 GB GPU's budget.
DEFAULT_NUM_CTX = 6144


def native_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate OpenAI-style content parts into Ollama's native chat shape."""
    converted: list[dict[str, Any]] = []
    for message in messages or []:
        content = message.get("content")
        images: list[str] = []
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url:
                        images.append(url.split(",", 1)[-1])
            content = "\n".join(texts)
        item: dict[str, Any] = {
            "role": str(message.get("role") or "user"),
            "content": content if isinstance(content, str) else "",
        }
        if images:
            item["images"] = images
        converted.append(item)
    return converted

#: Ollama's own capability vocabulary, mapped to Bread's.
_OLLAMA_CAPABILITIES = {
    "vision": IMAGE_INPUT,
    "completion": TEXT_INPUT,
    "tools": "FUNCTION_CALLING",
}


def native_root(base_url: str) -> str:
    """Strip the OpenAI-compatible ``/v1`` suffix to reach Ollama's own API."""
    raw = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    parts = urlsplit(raw)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


class OllamaAdapter(OpenAICompatAdapter):
    kind = "ollama"
    label = "Ollama (local)"

    def __init__(self, profile: ProviderProfile, api_key: str, **kwargs: Any):
        profile.base_url = (profile.base_url or DEFAULT_BASE_URL).rstrip("/")
        if not profile.capabilities:
            profile.capabilities = [TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON]
        profile.protocol = "chat_completions"
        super().__init__(profile, api_key, **kwargs)
        self.native_url = native_root(self.base_url)
        self.num_ctx = DEFAULT_NUM_CTX

    # ------------------------------------------------------------ native API
    def _native(self, method: str, path: str,
                payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call Ollama's own API, mapping its failures to Bread's vocabulary."""
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body:
            headers["Content-Type"] = "application/json"
        url = f"{self.native_url}{path}"
        try:
            status, _, raw = self._transport(method, url, headers, body)
        except NetworkError as error:
            raise LocalServiceUnavailableError(
                f"Ollama is not answering at {self.native_url}. Start Ollama and "
                f"test the connection again. ({error})"
            ) from error
        except ProviderError as error:
            if error.code in ("network_error", "local_service_unavailable"):
                raise LocalServiceUnavailableError(
                    f"Ollama is not answering at {self.native_url}. Start Ollama and "
                    "test the connection again."
                ) from error
            raise
        if status == 404:
            model = str((payload or {}).get("model") or (payload or {}).get("name") or "")
            raise ModelUnavailableError(
                f"Ollama has no installed model named '{model}'. Pull it first, then "
                "choose it again."
            )
        if status >= 300:
            detail = raw.decode("utf-8", "replace")[:200] if raw else ""
            raise ProviderError(
                f"Ollama rejected the request (HTTP {status}). {detail}".strip(),
                code="local_service_error",
                status=status,
            )
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProviderError(
                "Ollama returned a response that was not JSON.", code="invalid_response"
            ) from error

    def health(self) -> dict[str, Any]:
        """The server's version, or a clear 'not running' error."""
        return self._native("GET", "/api/version")

    def installed_models(self) -> list[dict[str, Any]]:
        data = self._native("GET", "/api/tags")
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []
        described: list[dict[str, Any]] = []
        for item in models:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            details = item.get("details") or {}
            described.append({
                "name": str(item["name"]),
                "size": int(item.get("size") or 0),
                "family": str(details.get("family") or ""),
                "parameters": str(details.get("parameter_size") or ""),
                "quantization": str(details.get("quantization_level") or ""),
                "capabilities": [str(value) for value in item.get("capabilities") or []],
            })
        return described

    def model_metadata(self, model: str | None = None) -> dict[str, Any]:
        """``/api/show`` for the selected model: families, towers, parameters."""
        target = (model or self.model or "").strip()
        if not target:
            raise ProviderError("Choose or enter a model ID for this provider.",
                                code="bad_config")
        data = self._native("POST", "/api/show", {"model": target})
        details = data.get("details") or {}
        model_info = data.get("model_info") or {}
        vision = any(
            str(key).startswith("vision.") or ".vision." in str(key)
            for key in model_info
        )
        return {
            "model": target,
            "family": str(details.get("family") or ""),
            "parameters": str(details.get("parameter_size") or ""),
            "quantization": str(details.get("quantization_level") or ""),
            "context_length": (details.get("context_length")
                               or model_info.get("general.context_length")),
            "vision_tower": vision,
        }

    def model_capabilities(self, model: str | None = None) -> list[str]:
        """Capabilities the *server* reports, not what the profile claims."""
        target = (model or self.model or "").strip()
        for entry in self.installed_models():
            if entry["name"] == target:
                return [str(value) for value in entry["capabilities"]]
        # Not in /api/tags under that exact tag: ask /api/show instead.
        metadata = self.model_metadata(target)
        return ["completion"] + (["vision"] if metadata["vision_tower"] else [])

    def supports_vision(self, model: str | None = None) -> bool:
        return "vision" in [value.lower() for value in self.model_capabilities(model)]

    def list_models(self) -> list[str]:
        names = sorted({entry["name"] for entry in self.installed_models()})
        if not names:
            raise ProviderError(
                "Ollama has no installed models. Pull one with 'ollama pull <model>' "
                "and try again.",
                code="models_unsupported",
            )
        return names

    # --------------------------------------------------------------- inference
    def _chat(self, messages: list[dict[str, Any]], *, model: str | None = None,
              json_mode: bool = True) -> str:
        """Native ``/api/chat``: real context size and real JSON mode.

        The OpenAI-compatible endpoint is kept for model discovery, but inference
        goes through Ollama's own API so the context window is not silently
        capped at 4096 tokens and multi-frame requests can succeed.
        """
        target = (model or self.model).strip()
        if not target:
            raise ProviderError("No model ID is configured for this provider.",
                                code="bad_config")
        payload: dict[str, Any] = {
            "model": target,
            "messages": native_messages([
                {"role": "system", "content": JSON_ONLY_INSTRUCTION}, *messages,
            ]),
            "stream": False,
            "options": {
                "temperature": self.profile.temperature,
                "num_predict": 900,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        data = self._native("POST", "/api/chat", payload)
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                f"{self.display_name} returned an empty completion.",
                code="empty_response",
            )
        return content.strip()

    # ----------------------------------------------------------------- probes
    def probe_text(self) -> dict[str, Any]:
        self.health()
        return super().probe_text()

    def probe_image(self) -> dict[str, Any]:
        if IMAGE_INPUT not in self.profile.capabilities:
            raise UnsupportedCapabilityError(
                f"{self.display_name} ({self.model}) is not configured for image input."
            )
        self.health()
        if not self.supports_vision():
            raise ModelUnavailableError(
                f"'{self.model}' is a text-only model: Ollama reports no vision tower, "
                "so Bread will not send frames to it. Choose a vision model such as "
                "qwen2.5vl:3b, or use text-assisted analysis with this one."
            )
        result = super().probe_image()
        result["message"] = (
            f"Image input accepted by {self.model}; Ollama reports the vision capability."
        )
        return result

    def probe_video(self) -> dict[str, Any]:
        raise UnsupportedCapabilityError(
            "Ollama has no documented native video input over the OpenAI-compatible "
            "API. Bread sends timestamped sampled frames instead."
        )

    def describe(self) -> dict[str, Any]:
        """A diagnostics payload for the settings UI and the verification script."""
        started = time.monotonic()
        version = self.health().get("version")
        installed = self.installed_models()
        metadata = self.model_metadata()
        return {
            "endpoint": self.native_url,
            "version": version,
            "model": self.model,
            "metadata": metadata,
            "capabilities": self.model_capabilities(),
            "installed": installed,
            "latencyMs": int((time.monotonic() - started) * 1000),
        }


def ensure_ok_json(raw: str, provider: str) -> dict[str, Any]:
    """Shared with the OpenAI-compatible probes; exported for the evaluator."""
    return _require_ok_json(raw, provider)
