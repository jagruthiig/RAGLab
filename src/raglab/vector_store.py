"""A small in-memory vector index using cosine similarity."""

from __future__ import annotations

import math
from dataclasses import dataclass

from raglab.chunking import Chunk


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A chunk and its cosine similarity to the search vector."""

    chunk: Chunk
    score: float


class VectorIndex:
    """Store chunk vectors and search them with exact cosine similarity.

    This implementation keeps vectors in memory and scans the full collection.
    It is useful as a transparent baseline before introducing a vector database.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._dimension: int | None = None

    @property
    def size(self) -> int:
        """Number of chunks currently stored."""
        return len(self._chunks)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks and their corresponding embeddings to the index."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        prepared: list[tuple[Chunk, tuple[float, ...]]] = []
        seen_ids: set[str] = set()

        for chunk, embedding in zip(chunks, embeddings, strict=True):
            if chunk.id in self._chunks or chunk.id in seen_ids:
                raise ValueError(f"Duplicate chunk id: {chunk.id}")

            vector = self._normalize(embedding)
            if self._dimension is not None and len(vector) != self._dimension:
                raise ValueError("All embeddings must have the same dimensions")
            if prepared and len(vector) != len(prepared[0][1]):
                raise ValueError("All embeddings must have the same dimensions")

            seen_ids.add(chunk.id)
            prepared.append((chunk, vector))

        if not prepared:
            return

        self._dimension = len(prepared[0][1])
        for chunk, vector in prepared:
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = vector

    def search(self, query_embedding: list[float], *, top_k: int = 5) -> list[SearchResult]:
        """Return the top-k chunks ranked by cosine similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not self._chunks:
            return []

        query = self._normalize(query_embedding)
        if len(query) != self._dimension:
            raise ValueError("Query embedding dimensions do not match the index")

        scored: list[tuple[int, SearchResult]] = []
        for position, (chunk_id, vector) in enumerate(self._vectors.items()):
            score = math.fsum(a * b for a, b in zip(query, vector, strict=True))
            scored.append((position, SearchResult(self._chunks[chunk_id], score)))

        scored.sort(key=lambda item: (-item[1].score, item[0]))
        return [result for _, result in scored[:top_k]]

    @staticmethod
    def _normalize(embedding: list[float]) -> tuple[float, ...]:
        if not embedding:
            raise ValueError("Embeddings cannot be empty")

        vector = tuple(float(value) for value in embedding)
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embeddings must contain only finite numbers")

        norm = math.sqrt(math.fsum(value * value for value in vector))
        if norm == 0:
            raise ValueError("Zero vectors cannot be compared with cosine similarity")

        return tuple(value / norm for value in vector)
