"""Combine dense and keyword retrieval with reciprocal rank fusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from raglab.chunking import Chunk
from raglab.vector_store import SearchResult


class Retriever(Protocol):
    """The small interface shared by RAGLab retrievers."""

    def add_chunks(self, chunks: Sequence[Chunk]) -> None: ...

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]: ...


class HybridRetriever:
    """Combine dense and BM25 rankings without comparing their raw scores."""

    def __init__(
        self,
        dense_retriever: Retriever,
        keyword_retriever: Retriever,
        *,
        rrf_k: int = 60,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0")

        self.dense_retriever = dense_retriever
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Add the same chunks to both retrieval indexes."""
        if not chunks:
            return

        self.dense_retriever.add_chunks(chunks)
        self.keyword_retriever.add_chunks(chunks)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Fuse the dense and BM25 rankings using reciprocal rank fusion."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results

    def retrieve_with_trace(
        self, query: str, *, top_k: int = 5
    ) -> tuple[list[SearchResult], dict[str, object]]:
        """Fuse both rankings and report component timing and candidate counts."""
        from time import perf_counter

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        details: dict[str, object] = {"rrf_k": self.rrf_k}
        component_counts: dict[str, int] = {}
        component_times: dict[str, float] = {}
        component_results = []
        for name, retriever in (
            ("dense", self.dense_retriever),
            ("bm25", self.keyword_retriever),
        ):
            started = perf_counter()
            traced = getattr(retriever, "retrieve_with_trace", None)
            if callable(traced):
                found, component_details = traced(query, top_k=top_k)
                details[name] = component_details
            else:
                found = retriever.retrieve(query, top_k=top_k)
            component_times[name] = (perf_counter() - started) * 1000
            component_counts[name] = len(found)
            component_results.append(found)
        dense_results, keyword_results = component_results
        details["component_latency_ms"] = component_times
        details["component_result_counts"] = component_counts

        fused: dict[str, tuple[SearchResult, float, int]] = {}
        next_order = 0

        for results in (dense_results, keyword_results):
            seen_in_ranking: set[str] = set()
            for rank, result in enumerate(results, start=1):
                chunk_id = result.chunk.id
                if chunk_id in seen_in_ranking:
                    continue
                seen_in_ranking.add(chunk_id)

                contribution = 1.0 / (self.rrf_k + rank)
                if chunk_id in fused:
                    original, score, order = fused[chunk_id]
                    fused[chunk_id] = (original, score + contribution, order)
                else:
                    fused[chunk_id] = (result, contribution, next_order)
                    next_order += 1

        ranked = sorted(fused.values(), key=lambda item: (-item[1], item[2]))
        results = [
            SearchResult(chunk=result.chunk, score=score)
            for result, score, _ in ranked[:top_k]
        ]
        details["unique_fused_candidates"] = len(fused)
        details["returned_count"] = len(results)
        return results, details
