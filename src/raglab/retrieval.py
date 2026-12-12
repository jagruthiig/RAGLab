"""Dense retrieval: turn a text query into vector search results."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.chunking import Chunk
from raglab.embedding import Embedder
from raglab.vector_store import SearchResult, VectorIndex


class DenseRetriever:
    """Embed chunks and questions, then search the vector index."""

    def __init__(self, embedder: Embedder, index: VectorIndex | None = None) -> None:
        self.embedder = embedder
        self.index = index if index is not None else VectorIndex()

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Embed and add chunks to the index."""
        if not chunks:
            return

        embeddings = self.embedder.embed([chunk.text for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise ValueError("The embedder must return one vector per chunk")

        self.index.add(list(chunks), embeddings)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return the most relevant chunks for a natural-language question."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query_embeddings = self.embedder.embed([query])
        if len(query_embeddings) != 1:
            raise ValueError("The embedder must return one vector for the query")

        return self.index.search(query_embeddings[0], top_k=top_k)
