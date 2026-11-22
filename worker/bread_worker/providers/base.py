"""Provider-neutral contract for Bread's optional AI analysis.

Bread's deterministic media pipeline is the preparation layer. This package is
the only place that talks to an inference provider: every adapter normalizes
authentication, timeouts, retries, rate limits, errors and the structured reply
so the highlight engine never contains provider-specific logic.

Capabilities are declared deliberately, never inferred. A model that accepts an
OpenAI-compatible chat request is not automatically a vision or video model.
``capabilities`` is what the provider profile claims (from the model catalog or
the user's configuration); ``verified`` is what Bread has actually observed from
a successful probe (see ``probe_text`` / ``probe_image`` / ``probe_video``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

TEXT_INPUT = "TEXT_INPUT"
IMAGE_INPUT = "IMAGE_INPUT"
NATIVE_VIDEO_INPUT = "NATIVE_VIDEO_INPUT"
AUDIO_INPUT = "AUDIO_INPUT"
STRUCTURED_JSON = "STRUCTURED_JSON"
FUNCTION_CALLING = "FUNCTION_CALLING"

ALL_CAPABILITIES = (
    TEXT_INPUT,
    IMAGE_INPUT,
    NATIVE_VIDEO_INPUT,
    AUDIO_INPUT,
    STRUCTURED_JSON,
    FUNCTION_CALLING,
)

CAPABILITY_LABELS = {
    TEXT_INPUT: "Text reasoning",
    IMAGE_INPUT: "Sampled images",
    NATIVE_VIDEO_INPUT: "Native video",
    AUDIO_INPUT: "Audio input",
    STRUCTURED_JSON: "Structured JSON",
    FUNCTION_CALLING: "Function calling",
}

#: How video understanding is produced. These are never interchangeable.
NATIVE_VIDEO = "native_video"
SAMPLED_FRAMES = "sampled_frames"
TEXT_ASSISTED = "text_assisted"

INPUT_MODES = (NATIVE_VIDEO, SAMPLED_FRAMES, TEXT_ASSISTED)

INPUT_MODE_LABELS = {
    NATIVE_VIDEO: "Native video analysis",
    SAMPLED_FRAMES: "Sampled-frame visual analysis",
    TEXT_ASSISTED: "Text-assisted analysis",
}

INPUT_MODE_NOTES = {
    NATIVE_VIDEO: "The provider receives a short video segment cut from your recording.",
    SAMPLED_FRAMES: (
        "Only a few still frames per window are sent; this is not continuous video "
        "understanding."
    ),
    TEXT_ASSISTED: (
        "No video or images are sent. The model judges the local transcript and "
        "detector evidence only."
    ),
}

PROTOCOLS = ("chat_completions", "responses", "gemini_native")

#: Loopback hosts that may run without credentials. A local server such as
#: Ollama authenticates nobody, so Bread must not invent a key for it; a cloud
#: endpoint always requires one.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def is_local_endpoint(url: str) -> bool:
    """True for a plain-http URL on this machine's loopback interface."""
    raw = (url or "").strip()
    if not raw:
        return False
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(raw)
    except ValueError:
        return False
    if parts.scheme.lower() != "http":
        return False
    host = (parts.hostname or "").strip().strip("[]").lower()
    return host in LOCAL_HOSTS

#: Status codes worth retrying with backoff.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

Transport = Callable[[str, str, dict[str, str], "bytes | None"],
                     "tuple[int, dict[str, str], bytes]"]


class ProviderError(RuntimeError):
    """A normalized provider failure that is safe to show to the user."""

    def __init__(self, message: str, *, code: str = "provider_error",
                 status: int | None = None, retryable: bool = False,
                 retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self),
                "status": self.status, "retryable": self.retryable}


class MissingKeyError(ProviderError):
    def __init__(self, message: str = "No API key is stored for this provider."):
        super().__init__(message, code="missing_key")


class LocalServiceUnavailableError(ProviderError):
    """A local inference server is not answering. Nothing else is retried for it."""

    def __init__(self, message: str):
        super().__init__(message, code="local_service_unavailable", retryable=True)


class AuthError(ProviderError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message, code="invalid_key", status=status)


class ModelUnavailableError(ProviderError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message, code="model_unavailable", status=status)


class RateLimitedError(ProviderError):
    """Quota or rate limit: retrying immediately cannot help."""

    def __init__(self, message: str, status: int | None = None,
                 retry_after: float | None = None):
        super().__init__(message, code="rate_limited", status=status,
                         retry_after=retry_after)


class NetworkError(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, code="network_error", retryable=True)


class UnsupportedCapabilityError(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, code="unsupported_capability")


class CancelledError(ProviderError):
    def __init__(self, message: str = "The analysis was stopped."):
        super().__init__(message, code="cancelled")


@dataclass
class ProviderProfile:
    """Non-secret provider configuration. The API key never lives here."""

    id: str = ""
    name: str = "Provider"
    kind: str = "custom"
    base_url: str = ""
    model: str = ""
    protocol: str = "chat_completions"
    capabilities: list[str] = field(default_factory=list)
    max_images: int = 3
    reasoning_model: str | None = None
    timeout_seconds: float = 120.0
    max_retries: int = 2
    temperature: float = 0.2

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ProviderProfile":
        data = data or {}

        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in data and data[name] is not None:
                    return data[name]
            return default

        raw_capabilities = pick("capabilities", default=[]) or []
        return cls(
            id=str(pick("id", default="") or ""),
            name=str(pick("name", default="Provider") or "Provider"),
            kind=str(pick("kind", "type", default="custom") or "custom").lower(),
            base_url=str(pick("baseUrl", "base_url", default="") or "").rstrip("/"),
            model=str(pick("model", default="") or "").strip(),
            protocol=str(pick("protocol", default="chat_completions")
                         or "chat_completions"),
            capabilities=[str(item) for item in raw_capabilities
                          if str(item) in ALL_CAPABILITIES],
            max_images=max(1, min(8, int(pick("maxImages", "max_images", default=3) or 3))),
            reasoning_model=(pick("reasoningModel", "reasoning_model") or None),
            timeout_seconds=max(10.0, float(pick("timeoutSeconds", "timeout_seconds",
                                                 default=120) or 120)),
            max_retries=max(0, min(5, int(pick("maxRetries", "max_retries", default=2) or 0))),
            temperature=max(0.0, min(1.0, float(pick("temperature", default=0.2) or 0.0))),
        )

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    @property
    def is_local(self) -> bool:
        return is_local_endpoint(self.base_url)

    @property
    def requires_key(self) -> bool:
        """Local loopback endpoints are keyless; everything else needs a key."""
        return not self.is_local


def resolve_input_mode(profile: ProviderProfile, requested: str | None) -> str:
    """Pick the analysis mode, or refuse instead of silently degrading.

    ``auto`` chooses the strongest declared modality. An explicit request that
    the profile does not declare is an error: Bread never pretends a text-only
    model saw a frame.
    """
    requested = (requested or "auto").strip().lower()
    declared = set(profile.capabilities)
    if requested in ("", "auto"):
        if NATIVE_VIDEO_INPUT in declared:
            return NATIVE_VIDEO
        if IMAGE_INPUT in declared:
            return SAMPLED_FRAMES
        if TEXT_INPUT in declared:
            return TEXT_ASSISTED
        raise UnsupportedCapabilityError(
            f"{profile.name} declares no input capability Bread can use."
        )
    if requested in (NATIVE_VIDEO, "video"):
        if NATIVE_VIDEO_INPUT not in declared:
            raise UnsupportedCapabilityError(
                f"{profile.name} ({profile.model}) is not configured for native video "
                "input. Choose sampled frames or text-assisted analysis instead."
            )
        return NATIVE_VIDEO
    if requested in (SAMPLED_FRAMES, "frames", "image"):
        if IMAGE_INPUT not in declared:
            raise UnsupportedCapabilityError(
                f"{profile.name} ({profile.model}) is not configured for image input. "
                "Choose text-assisted analysis instead."
            )
        return SAMPLED_FRAMES
    if requested in (TEXT_ASSISTED, "text"):
        if TEXT_INPUT not in declared:
            raise UnsupportedCapabilityError(
                f"{profile.name} ({profile.model}) is not configured for text input."
            )
        return TEXT_ASSISTED
    raise UnsupportedCapabilityError(f"Unknown analysis mode '{requested}'.")


class ProviderAdapter:
    """The contract every provider adapter implements."""

    kind = "custom"
    label = "Provider"

    def __init__(self, profile: ProviderProfile, api_key: str, *,
                 transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        key = (api_key or "").strip()
        if not key and profile.requires_key:
            raise MissingKeyError()
        # A keyless local endpoint keeps an empty key: adapters must then send no
        # Authorization header at all rather than a placeholder credential.
        self._api_key = key
        self._sleep = sleep
        self.profile = profile
        self.model = profile.model
        self.display_name = profile.name or self.label

    def __repr__(self) -> str:  # never leak the key through repr()/logs
        return f"{type(self).__name__}(model={self.model!r})"

    # -- capabilities -------------------------------------------------------
    def declared_capabilities(self) -> list[str]:
        return list(self.profile.capabilities)

    # -- diagnostics --------------------------------------------------------
    def probe_text(self) -> dict[str, Any]:
        raise UnsupportedCapabilityError(
            f"{self.display_name} does not support a text generation test."
        )

    def probe_image(self) -> dict[str, Any]:
        raise UnsupportedCapabilityError(
            f"{self.display_name} has no documented image input to test."
        )

    def probe_video(self) -> dict[str, Any]:
        raise UnsupportedCapabilityError(
            f"{self.display_name} has no documented native video input to test."
        )

    def list_models(self) -> list[str]:
        raise ProviderError(
            f"{self.display_name} does not publish a model list. Enter the model ID manually.",
            code="models_unsupported",
        )

    # -- assessment ---------------------------------------------------------
    def assess_text(self, prompt: str) -> str:
        raise UnsupportedCapabilityError(
            f"{self.display_name} cannot be used for text-assisted analysis."
        )

    def assess_frames(self, frames: list[dict[str, Any]], prompt: str) -> str:
        raise UnsupportedCapabilityError(
            f"{self.display_name} cannot accept sampled frames."
        )

    def assess_video(self, segment_path: str, prompt: str) -> str:
        raise UnsupportedCapabilityError(
            f"{self.display_name} cannot accept a native video segment."
        )

    def with_model(self, model: str) -> "ProviderAdapter":
        """Return a clone bound to another model of the same provider."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.model = model
        return clone

    def cleanup(self) -> None:
        """Release provider-side resources created for this run, if any."""

    def close(self) -> None:
        """Best-effort teardown after a run."""


def classify_status(provider: str, status: int, detail: str, model: str,
                    headers: dict[str, str] | None = None) -> ProviderError:
    """Map an HTTP status to the normalized Bread error vocabulary."""
    suffix = f" {detail}" if detail else ""
    if status in (401, 403):
        return AuthError(
            f"{provider} rejected the stored API key.{suffix}".strip(), status
        )
    if status == 404:
        return ModelUnavailableError(
            f"{provider} model '{model}' is not available for this key.{suffix}".strip(),
            status,
        )
    if status == 429:
        return RateLimitedError(
            f"{provider} reports its rate limit or quota for '{model}' is exhausted."
            f"{suffix}".strip(),
            status,
            retry_after=retry_after_seconds(headers or {}),
        )
    if status in (400, 422):
        lowered = detail.lower()
        if "model" in lowered and ("not" in lowered or "unknown" in lowered):
            return ModelUnavailableError(
                f"{provider} rejected model '{model}'.{suffix}".strip(), status
            )
        return ProviderError(
            f"{provider} rejected the request.{suffix}".strip(),
            code="bad_request", status=status,
        )
    if status in RETRYABLE_STATUS:
        return ProviderError(
            f"{provider} is temporarily unavailable (HTTP {status}).{suffix}".strip(),
            code="provider_error", status=status, retryable=True,
        )
    return ProviderError(
        f"{provider} request failed (HTTP {status}).{suffix}".strip(),
        code="http_error", status=status,
    )


def classify_transport_error(provider: str, error: Exception, url: str) -> ProviderError:
    """A connection failure to a local server is not a network outage."""
    detail = str(error)
    if "refused" in detail.lower() or "actively refused" in detail.lower():
        return LocalServiceUnavailableError(
            f"{provider} is not running at {url}. Start it, then test the connection again."
        )
    return NetworkError(f"Network error contacting the provider: {detail}")


def retry_after_seconds(headers: dict[str, str]) -> float | None:
    value = next((item for key, item in headers.items()
                  if key.lower() == "retry-after"), None)
    if not value:
        return None
    try:
        return max(0.0, min(30.0, float(value)))
    except ValueError:
        return None


def redact(text: str, secret: str) -> str:
    """Remove a credential from any provider-supplied diagnostic text."""
    if not text:
        return ""
    cleaned = text
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned[:300]


def safe_error_text(payload: bytes, secret: str = "") -> str:
    """Extract a short, credential-free error detail from a JSON HTTP body."""
    if not payload:
        return ""
    raw = payload.decode("utf-8", "replace")
    import json

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return redact(raw, secret)
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return redact(str(error.get("message") or ""), secret)
        if isinstance(error, str):
            return redact(error, secret)
        detail = data.get("detail") or data.get("message")
        if isinstance(detail, str):
            return redact(detail, secret)
    return redact(str(data), secret)
