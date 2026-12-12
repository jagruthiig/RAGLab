"""Text embedding interface and a local Sentence Transformers implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """Interface expected by components that need text vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Convert texts into vectors, preserving input order."""
        ...


class SentenceTransformerEmbedder:
    """Create normalized embeddings with a locally run Sentence Transformers model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Sentence Transformers is optional. Install it with "
                'pip install -e ".[embeddings]".'
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalized vector for each input text."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")

        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]
