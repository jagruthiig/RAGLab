"""Metrics and helpers for evaluating retrieval quality."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from raglab.chunking import Chunk
from raglab.vector_store import SearchResult


class Retriever(Protocol):
    """The retrieval interface needed by the evaluator."""

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]: ...


@dataclass(frozen=True, slots=True)
class SourceEvaluationCase:
    """A query and relevance grades assigned to source documents."""

    query: str
    relevance: Mapping[str, int]

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must be a non-empty string")
        if not self.relevance:
            raise ValueError("source relevance must contain at least one source")
        if any(not source for source in self.relevance):
            raise ValueError("source names cannot be empty")
        if any(
            not isinstance(grade, int) or isinstance(grade, bool) or grade < 0
            for grade in self.relevance.values()
        ):
            raise ValueError("source relevance grades must be non-negative integers")
        if not any(grade > 0 for grade in self.relevance.values()):
            raise ValueError("source relevance must include at least one positive value")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """A query and the relevance grades assigned to its expected chunks."""

    query: str
    relevance: Mapping[str, int]

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must be a non-empty string")
        if not self.relevance:
            raise ValueError("relevance must contain at least one relevant chunk")
        if any(not chunk_id for chunk_id in self.relevance):
            raise ValueError("relevance chunk IDs cannot be empty")
        if any(
            not isinstance(grade, int) or isinstance(grade, bool) or grade < 0
            for grade in self.relevance.values()
        ):
            raise ValueError("relevance grades must be non-negative integers")
        if not any(grade > 0 for grade in self.relevance.values()):
            raise ValueError("relevance grades must include at least one positive value")


def _unique_in_order(chunk_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(chunk_ids))


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str],
    k: int,
) -> float:
    """Return the fraction of relevant chunks found in the first k results."""
    if k <= 0:
        raise ValueError("k must be greater than 0")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids cannot be empty")
    retrieved = _unique_in_order(retrieved_ids[:k])
    return len(set(retrieved) & relevant) / len(relevant)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result, or zero."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids cannot be empty")
    for rank, chunk_id in enumerate(_unique_in_order(retrieved_ids), start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
) -> float:
    """Return normalized discounted cumulative gain using graded relevance."""
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if not relevance:
        raise ValueError("relevance cannot be empty")
    if any(
        not isinstance(grade, int) or isinstance(grade, bool) or grade < 0
        for grade in relevance.values()
    ):
        raise ValueError("relevance grades must be non-negative integers")
    if not any(grade > 0 for grade in relevance.values()):
        raise ValueError("relevance must contain a positive relevance grade")

    retrieved = _unique_in_order(retrieved_ids)[:k]

    def gain(grade: int, rank: int) -> float:
        return (2**grade - 1) / math.log2(rank + 1)

    dcg = math.fsum(
        gain(relevance.get(chunk_id, 0), rank)
        for rank, chunk_id in enumerate(retrieved, start=1)
    )
    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = math.fsum(
        gain(grade, rank)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_retriever(
    retriever: Retriever,
    cases: Sequence[EvaluationCase],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Evaluate a retriever and return mean metrics across all query cases."""
    if not cases:
        raise ValueError("cases must contain at least one evaluation case")
    if not ks or any(k <= 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers")

    ordered_ks = tuple(sorted(ks))
    max_k = ordered_ks[-1]
    totals = {f"recall@{k}": 0.0 for k in ordered_ks}
    totals.update({f"ndcg@{k}": 0.0 for k in ordered_ks})
    totals["mrr"] = 0.0

    for case in cases:
        results = retriever.retrieve(case.query, top_k=max_k)
        retrieved_ids = [result.chunk.id for result in results]
        relevant_ids = {
            chunk_id for chunk_id, grade in case.relevance.items() if grade > 0
        }

        for k in ordered_ks:
            totals[f"recall@{k}"] += recall_at_k(retrieved_ids, relevant_ids, k)
            totals[f"ndcg@{k}"] += ndcg_at_k(retrieved_ids, case.relevance, k)
        totals["mrr"] += reciprocal_rank(retrieved_ids, relevant_ids)

    return {name: value / len(cases) for name, value in totals.items()}



def evaluate_retriever_by_source(
    retriever: Retriever,
    cases: Sequence[SourceEvaluationCase],
    *,
    ks: Sequence[int] = (1, 3, 5),
    candidate_k: int | None = None,
) -> dict[str, float]:
    """Evaluate retrieval after collapsing ranked chunks to unique source files.

    A source contributes at most once, at the rank of its first retrieved
    chunk. This makes the denominator independent of how many chunks a source
    produces under a particular chunking configuration.
    """
    if not cases:
        raise ValueError("cases must contain at least one source evaluation case")
    if not ks or any(
        not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in ks
    ) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers")

    ordered_ks = tuple(sorted(ks))
    max_k = ordered_ks[-1]
    retrieval_k = max_k if candidate_k is None else candidate_k
    if (
        not isinstance(retrieval_k, int) or isinstance(retrieval_k, bool)
        or retrieval_k < max_k
    ):
        raise ValueError("candidate_k must be an integer at least as large as max K")
    totals = {f"source_recall@{k}": 0.0 for k in ordered_ks}
    totals.update({f"source_ndcg@{k}": 0.0 for k in ordered_ks})
    totals["source_mrr"] = 0.0

    for case in cases:
        # Fetch a full candidate ranking when the caller knows corpus size;
        # otherwise use max K as the bounded default.
        results = retriever.retrieve(case.query, top_k=retrieval_k)
        ranked_sources = list(dict.fromkeys(
            result.chunk.metadata.get("source", "")
            for result in results
            if result.chunk.metadata.get("source", "")
        ))
        relevant_sources = {
            source for source, grade in case.relevance.items() if grade > 0
        }
        for k in ordered_ks:
            totals[f"source_recall@{k}"] += recall_at_k(
                ranked_sources, relevant_sources, k
            )
            totals[f"source_ndcg@{k}"] += ndcg_at_k(
                ranked_sources, case.relevance, k
            )
        totals["source_mrr"] += reciprocal_rank(ranked_sources, relevant_sources)

    return {name: value / len(cases) for name, value in totals.items()}
