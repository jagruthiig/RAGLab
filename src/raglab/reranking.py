"""Cross-encoder reranking for an existing retrieval candidate list."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from raglab.chunking import Chunk
from raglab.vector_store import SearchResult


class CandidateReranker(Protocol):
    """Interface for components that rerank retrieved candidates."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]: ...


class CrossEncoderReranker:
    """Score query-chunk pairs jointly with a Sentence Transformers cross-encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Cross-encoder reranking uses the optional Sentence Transformers package. "
                'Install it with pip install -e ".[embeddings]".'
            ) from exc

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Return candidates sorted by cross-encoder relevance score."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None")
        if not candidates:
            return []

        pairs = [(query, result.chunk.text) for result in candidates]
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        if len(scores) != len(candidates):
            raise ValueError("The cross-encoder must return one score per candidate")

        ranked: list[tuple[int, SearchResult]] = []
        for position, (candidate, raw_score) in enumerate(
            zip(candidates, scores, strict=True)
        ):
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError("Cross-encoder scores must be finite")
            ranked.append(
                (
                    position,
                    SearchResult(chunk=candidate.chunk, score=score),
                )
            )

        ranked.sort(key=lambda item: (-item[1].score, item[0]))
        limit = len(ranked) if top_k is None else top_k
        return [result for _, result in ranked[:limit]]


class RerankedRetriever:
    """Retrieve a larger candidate pool, then rerank it with a cross-encoder."""

    def __init__(
        self,
        retriever: object,
        reranker: CandidateReranker,
        *,
        candidate_k: int = 20,
    ) -> None:
        if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")

        retrieve = getattr(retriever, "retrieve", None)
        add_chunks = getattr(retriever, "add_chunks", None)
        if not callable(retrieve) or not callable(add_chunks):
            raise TypeError("retriever must provide add_chunks() and retrieve()")

        self.retriever = retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Add documents to the underlying first-stage retriever."""
        self.retriever.add_chunks(chunks)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Retrieve candidates and return the best cross-encoder reranked results."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results

    def retrieve_with_trace(
        self, query: str, *, top_k: int = 5
    ) -> tuple[list[SearchResult], dict[str, object]]:
        """Run first-stage retrieval and reranking with timing metadata."""
        from time import perf_counter

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        requested_candidates = max(top_k, self.candidate_k)
        started = perf_counter()
        traced = getattr(self.retriever, "retrieve_with_trace", None)
        if callable(traced):
            candidates, base_details = traced(query, top_k=requested_candidates)
        else:
            candidates = self.retriever.retrieve(query, top_k=requested_candidates)
            base_details = {"strategy": type(self.retriever).__name__}
        retrieval_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        results = self.reranker.rerank(query, candidates, top_k=top_k)
        rerank_ms = (perf_counter() - started) * 1000
        return results, {
            "first_stage": base_details,
            "first_stage_latency_ms": retrieval_ms,
            "reranking_latency_ms": rerank_ms,
            "candidate_k": requested_candidates,
            "candidate_count": len(candidates),
            "reranked_count": len(results),
            "reranker": type(self.reranker).__name__,
            "reranker_model": getattr(self.reranker, "model_name", None),
        }
