"""Groq adapter.

Groq exposes an OpenAI-compatible Chat Completions API at
``https://api.groq.com/openai/v1`` with bearer authentication. This adapter adds
Groq's documented model catalog on top of the shared OpenAI-compatible client.

Capability policy:
* ``openai/gpt-oss-120b`` / ``openai/gpt-oss-20b`` are reasoning models that
  accept **text** only. They are never advertised as seeing video or images.
* ``qwen/qwen3.8-27b`` is Groq's documented text-and-image model, limited to
  three images per request. It is sampled-frame vision, not native video.
"""

from __future__ import annotations

from .base import (
    IMAGE_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    ProviderProfile,
    ProviderError,
)
from .openai_compat import OpenAICompatAdapter

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

GPT_OSS_120B = "openai/gpt-oss-120b"
GPT_OSS_20B = "openai/gpt-oss-20b"
QWEN_VISION = "qwen/qwen3.8-27b"

GROQ_MODELS: list[dict[str, object]] = [
    {
        "id": GPT_OSS_120B,
        "label": "GPT-OSS 120B \u00b7 text reasoning",
        "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
        "maxImages": 0,
        "note": ("Text-only reasoning model: transcripts and local detector evidence, "
                 "no video or image input."),
    },
    {
        "id": GPT_OSS_20B,
        "label": "GPT-OSS 20B \u00b7 fast text reasoning",
        "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
        "maxImages": 0,
        "note": "Text-only reasoning model, selectable where Groq serves it.",
    },
    {
        "id": QWEN_VISION,
        "label": "Qwen 3.8 27B \u00b7 sampled images",
        "capabilities": [TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
        "maxImages": 3,
        "note": ("Groq's documented vision model: up to three images per request. "
                 "Bread sends sampled frames, not a video file."),
    },
]

_TEXT_CAPABILITIES = [TEXT_INPUT, STRUCTURED_JSON]
_VISION_CAPABILITIES = [TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON]


class GroqAdapter(OpenAICompatAdapter):
    kind = "groq"
    label = "Groq"

    def __init__(self, profile: ProviderProfile, api_key: str, **kwargs):
        if not profile.base_url:
            profile.base_url = DEFAULT_BASE_URL
        if not profile.model:
            profile.model = GPT_OSS_120B
        if not profile.capabilities:
            profile.capabilities = list(_capabilities_for(profile.model))
        profile.max_images = 3 if IMAGE_INPUT in profile.capabilities else 0
        super().__init__(profile, api_key, **kwargs)

    def probe_video(self):
        raise ProviderError(
            "Groq does not document native video-file input. Bread sends sampled "
            "frames to a vision model instead.",
            code="unsupported_capability",
        )


def _capabilities_for(model: str) -> list[str]:
    for entry in GROQ_MODELS:
        if entry["id"] == model:
            return list(entry["capabilities"])  # type: ignore[arg-type]
    # Unknown model IDs are treated as text-only until a vision probe passes.
    return list(_TEXT_CAPABILITIES)
