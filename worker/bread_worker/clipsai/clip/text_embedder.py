"""Sentence embeddings for TextTiling (upstream ClipsAI, model configurable).

Upstream hard-codes ``SentenceTransformer("all-roberta-large-v1")``. Bread keeps
that model as the default but lets the caller choose a local model directory and
PyTorch device so constrained machines can use a smaller embedding model.
"""

import torch

DEFAULT_MODEL = "all-roberta-large-v1"
DEFAULT_DEVICE = "cpu"


class TextEmbedder:
    """Embeds sentences with a SentenceTransformer model."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name or DEFAULT_MODEL
        self._device = device or DEFAULT_DEVICE
        self.__model = SentenceTransformer(self._model_name, device=self._device)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    def embed_sentences(self, sentences: list) -> torch.Tensor:
        """Create one embedding per sentence (N x E)."""
        if not sentences:
            return torch.empty((0, 0))
        vectors = self.__model.encode(
            sentences,
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return torch.tensor(vectors)

    def unload(self) -> None:
        self.__model = None
        if self._device == "cuda":
            torch.cuda.empty_cache()
