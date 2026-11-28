"""Local sentence-embedding model for ClipsAI's TextTiling step.

ClipsAI's upstream ``TextEmbedder`` loads ``all-roberta-large-v1`` (about 1.4 GB,
355M parameters). Bread keeps that model as an option but defaults to
``all-MiniLM-L6-v2`` (about 90 MB, 22M parameters), which fits the 4 GB VRAM
target and is roughly six times faster on CPU. The embedding algorithm itself is
ClipsAI's, unmodified.

No model is ever downloaded at analysis time: Bread resolves a local directory
and reports a precise error when it is missing.
"""

from __future__ import annotations

import os

from .models import find_model_dir

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
UPSTREAM_MODEL = "all-roberta-large-v1"

_KNOWN_DIRS = {
    "sentence-transformers/all-MiniLM-L6-v2": ["text-embedding/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"],
    "all-MiniLM-L6-v2": ["text-embedding/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"],
    "all-roberta-large-v1": ["text-embedding/all-roberta-large-v1", "all-roberta-large-v1"],
}


class EmbeddingModelMissing(RuntimeError):
    code = "embedding_model_missing"


def resolve_model(model_name: str | None = None) -> tuple[str, str]:
    """Return ``(local_path_or_name, display_name)`` for the embedding model."""
    requested = (model_name or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    explicit = os.environ.get("BREAD_EMBEDDING_MODEL", "").strip()
    if explicit and os.path.isdir(explicit):
        return explicit, os.path.basename(explicit.rstrip("\\/"))

    names = [requested, *_KNOWN_DIRS.get(requested, [])]
    candidates = [name for name in names if name]
    slug = requested.rsplit("/", 1)[-1]
    candidates.append(f"text-embedding/{slug}")

    found = find_model_dir(candidates, "config.json")
    if found is not None:
        return str(found), found.name
    raise EmbeddingModelMissing(
        "The local sentence-embedding model for topic detection is missing. "
        "Expected .models/text-embedding/all-MiniLM-L6-v2 (bundled with Bread) or "
        "set BREAD_EMBEDDING_MODEL to a local SentenceTransformer directory."
    )


def device_plan(preference: str | None = None) -> tuple[str, str]:
    """Return ``(torch_device, reason)`` honoring the requested device."""
    wants_cuda = (preference or "auto").lower() in {"auto", "cuda", "gpu"}
    try:
        import torch

        if wants_cuda and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return "cuda", f"CUDA available ({name})"
        if (preference or "").lower() == "cuda":
            return "cpu", "CUDA was requested but this Python build has no CUDA device"
        return "cpu", "CPU inference"
    except Exception:
        return "cpu", "CPU inference (PyTorch unavailable)"


def create_embedder(config: dict | None = None):
    """Create ClipsAI's TextEmbedder against a local model directory."""
    from .clipsai.clip.text_embedder import TextEmbedder

    settings = config or {}
    path, display = resolve_model(settings.get("model") or DEFAULT_MODEL)
    device, reason = device_plan(settings.get("device"))
    embedder = TextEmbedder(model_name=path, device=device)
    return embedder, {"model": display, "device": device, "device_reason": reason,
                      "model_path": path}
