"""Provider registry: the single place that chooses an adapter.

Adding a provider means adding an adapter module and one entry in
``PROVIDER_KINDS`` / ``create_adapter``. The highlight engine never imports a
provider module directly, and nothing in this package decides what to analyse.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from .. import ai
from .base import (
    ALL_CAPABILITIES,
    CAPABILITY_LABELS,
    INPUT_MODE_LABELS,
    INPUT_MODE_NOTES,
    INPUT_MODES,
    NATIVE_VIDEO_INPUT,
    IMAGE_INPUT,
    TEXT_INPUT,
    CancelledError,
    LocalServiceUnavailableError,
    MissingKeyError,
    ProviderAdapter,
    ProviderError,
    is_local_endpoint,
    ProviderProfile,
    RateLimitedError,
    Transport,
    UnsupportedCapabilityError,
    resolve_input_mode,
)
from .gemini_adapter import GEMINI_MODELS, GeminiAdapter
from .groq import DEFAULT_BASE_URL as GROQ_BASE_URL, GROQ_MODELS, GroqAdapter
from .ollama import DEFAULT_BASE_URL as OLLAMA_BASE_URL, OllamaAdapter
from .openai_compat import OpenAICompatAdapter


def provider_catalog() -> dict[str, Any]:
    """Non-secret defaults the settings UI offers for each provider type."""
    return {
        "capabilities": {name: CAPABILITY_LABELS[name] for name in ALL_CAPABILITIES},
        "inputModes": {name: {"label": INPUT_MODE_LABELS[name],
                              "note": INPUT_MODE_NOTES[name]} for name in INPUT_MODES},
        "kinds": [
            {
                "kind": "gemini",
                "label": "Google Gemini",
                "protocol": "gemini_native",
                "protocols": ["gemini_native"],
                "baseUrl": "https://generativelanguage.googleapis.com",
                "baseUrlEditable": True,
                "capabilities": [TEXT_INPUT, IMAGE_INPUT, NATIVE_VIDEO_INPUT,
                                 "STRUCTURED_JSON"],
                "models": [
                    {
                        "id": model,
                        "label": model,
                        "capabilities": [TEXT_INPUT, IMAGE_INPUT,
                                         NATIVE_VIDEO_INPUT, "STRUCTURED_JSON"],
                        "maxImages": 8,
                        "note": ("Native video: Bread uploads one short segment per "
                                 "window. Video support also depends on the account tier."),
                    }
                    for model in GEMINI_MODELS
                ],
                "documentation": "https://ai.google.dev/gemini-api/docs",
            },
            {
                "kind": "groq",
                "label": "Groq",
                "protocol": "chat_completions",
                "protocols": ["chat_completions"],
                "baseUrl": GROQ_BASE_URL,
                "baseUrlEditable": True,
                "capabilities": [TEXT_INPUT, IMAGE_INPUT, "STRUCTURED_JSON"],
                "models": GROQ_MODELS,
                "documentation": "https://console.groq.com/docs/overview",
            },
            {
                "kind": "ollama",
                "label": "Ollama (local)",
                "protocol": "chat_completions",
                "protocols": ["chat_completions"],
                "baseUrl": OLLAMA_BASE_URL,
                "baseUrlEditable": True,
                "capabilities": [TEXT_INPUT, IMAGE_INPUT, "STRUCTURED_JSON"],
                "models": [],
                "requiresKey": False,
                "note": (
                    "Runs on this machine: no account, no key and nothing leaves the "
                    "device. Model capabilities are read from the Ollama server, so a "
                    "text-only model is never treated as vision-capable."
                ),
                "documentation": "https://docs.ollama.com/api",
            },
            {
                "kind": "custom",
                "label": "Custom OpenAI-compatible",
                "protocol": "chat_completions",
                "protocols": ["chat_completions", "responses"],
                "baseUrl": "",
                "baseUrlEditable": True,
                "capabilities": [TEXT_INPUT, IMAGE_INPUT, "STRUCTURED_JSON"],
                "models": [],
                "documentation": "",
            },
        ],
        "maxImages": 8,
    }


def create_adapter(profile: ProviderProfile, api_key: str, *,
                   transport: Transport | None = None,
                   sleep: Callable[[float], None] = time.sleep) -> ProviderAdapter:
    kind = (profile.kind or "custom").lower()
    if kind == "gemini":
        profile.capabilities = profile.capabilities or [
            TEXT_INPUT, IMAGE_INPUT, NATIVE_VIDEO_INPUT, "STRUCTURED_JSON"
        ]
        return GeminiAdapter(profile, api_key, transport=transport, sleep=sleep)
    if kind == "groq":
        return GroqAdapter(profile, api_key, transport=transport, sleep=sleep)
    if kind == "ollama":
        return OllamaAdapter(profile, api_key, transport=transport, sleep=sleep)
    if kind == "custom":
        return OpenAICompatAdapter(profile, api_key, transport=transport, sleep=sleep)
    raise ProviderError(
        f"'{kind}' is not a supported provider type. Bread supports Gemini, Groq "
        "and OpenAI-compatible endpoints.",
        code="unsupported_provider",
    )


__all__ = [
    "GEMINI_MODELS",
    "GROQ_MODELS",
    "OLLAMA_BASE_URL",
    "OllamaAdapter",
    "CancelledError",
    "MissingKeyError",
    "ProviderAdapter",
    "ProviderError",
    "ProviderProfile",
    "RateLimitedError",
    "UnsupportedCapabilityError",
    "create_adapter",
    "provider_catalog",
    "resolve_input_mode",
    "ai",
]
