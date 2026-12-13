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
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results

    def retrieve_with_trace(
        self, query: str, *, top_k: int = 5
    ) -> tuple[list[SearchResult], dict[str, object]]:
        """Retrieve results and return safe execution metadata for observability."""
        from time import perf_counter

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        started = perf_counter()
        query_embeddings = self.embedder.embed([query])
        embedding_ms = (perf_counter() - started) * 1000
        if len(query_embeddings) != 1:
            raise ValueError("The embedder must return one vector for the query")

        started = perf_counter()
        results = self.index.search(query_embeddings[0], top_k=top_k)
        search_ms = (perf_counter() - started) * 1000
        return results, {
            "query_embedding_ms": embedding_ms,
            "vector_search_ms": search_ms,
            "index_size": len(self.index),
            "embedding_dimension": len(query_embeddings[0]),
        }
