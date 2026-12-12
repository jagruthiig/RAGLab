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
class PassageJudgment:
    """A judged evidence span in a source document."""

    id: str
    source: str
    start_char: int
    end_char: int
    grade: int

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.source.strip():
            raise ValueError("passage id and source must be non-empty")
        if self.start_char < 0 or self.end_char <= self.start_char:
            raise ValueError("passage offsets must satisfy 0 <= start_char < end_char")
        if (
            not isinstance(self.grade, int) or isinstance(self.grade, bool)
            or self.grade < 0
        ):
            raise ValueError("passage grade must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class PassageEvaluationCase:
    """A query and its explicitly judged answer-bearing evidence spans."""

    query: str
    passages: tuple[PassageJudgment, ...]

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must be a non-empty string")
        if not self.passages:
            raise ValueError("passages must contain at least one judgment")
        if len({passage.id for passage in self.passages}) != len(self.passages):
            raise ValueError("passage IDs must be unique within a case")
        if not any(passage.grade > 0 for passage in self.passages):
            raise ValueError("passages must include at least one positive grade")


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
        or retrieval_k <= 0
    ):
        raise ValueError("candidate_k must be a positive integer")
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



def evaluate_retriever_by_passage(
    retriever: Retriever,
    cases: Sequence[PassageEvaluationCase],
    *,
    ks: Sequence[int] = (1, 3, 5),
    candidate_k: int | None = None,
) -> dict[str, float]:
    """Evaluate whether retrieved chunks overlap explicitly judged evidence spans.

    A passage is counted once, at the rank of its first overlapping chunk.
    Offsets are relative to the normalized source text used during ingestion.
    """
    if not cases:
        raise ValueError("cases must contain at least one passage evaluation case")
    if not ks or any(
        not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in ks
    ) or len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique positive integers")

    ordered_ks = tuple(sorted(ks))
    max_k = ordered_ks[-1]
    retrieval_k = max_k if candidate_k is None else candidate_k
    if (
        not isinstance(retrieval_k, int) or isinstance(retrieval_k, bool)
        or retrieval_k <= 0
    ):
        raise ValueError("candidate_k must be a positive integer")

    totals = {f"passage_recall@{k}": 0.0 for k in ordered_ks}
    totals.update({f"passage_ndcg@{k}": 0.0 for k in ordered_ks})
    totals["passage_mrr"] = 0.0

    totals.update({f"passage_coverage@{k}": 0.0 for k in ordered_ks})
    totals.update({f"passage_complete_recall@{k}": 0.0 for k in ordered_ks})

    for case in cases:
        results = retriever.retrieve(case.query, top_k=retrieval_k)
        passage_grades = {passage.id: passage.grade for passage in case.passages}
        relevant_passages = {
            passage_id for passage_id, grade in passage_grades.items() if grade > 0
        }
        ranked_passages: list[str] = []
        for result in results:
            source = result.chunk.metadata.get("source", "")
            chunk_start = result.chunk.start_char
            chunk_end = result.chunk.end_char
            for passage in case.passages:
                if (
                    passage.grade > 0
                    and passage.source == source
                    and chunk_start < passage.end_char
                    and chunk_end > passage.start_char
                    and passage.id not in ranked_passages
                ):
                    ranked_passages.append(passage.id)

        for k in ordered_ks:
            top_chunks = results[:k]
            coverage_values: list[float] = []
            complete_count = 0
            for passage in case.passages:
                if passage.grade <= 0:
                    continue
                intervals: list[tuple[int, int]] = []
                for result in top_chunks:
                    chunk = result.chunk
                    if chunk.metadata.get("source", "") != passage.source:
                        continue
                    start = max(chunk.start_char, passage.start_char)
                    end = min(chunk.end_char, passage.end_char)
                    if start < end:
                        intervals.append((start, end))

                # Merge intervals so overlapping chunks never count the same
                # evidence characters twice.
                covered = 0
                current_start: int | None = None
                current_end: int | None = None
                for start, end in sorted(intervals):
                    if current_start is None:
                        current_start, current_end = start, end
                    elif start <= current_end:
                        current_end = max(current_end, end)
                    else:
                        covered += current_end - current_start
                        current_start, current_end = start, end
                if current_start is not None and current_end is not None:
                    covered += current_end - current_start

                passage_length = passage.end_char - passage.start_char
                coverage = covered / passage_length
                coverage_values.append(coverage)
                if coverage == 1.0:
                    complete_count += 1

            totals[f"passage_recall@{k}"] += recall_at_k(
                ranked_passages, relevant_passages, k
            )
            totals[f"passage_ndcg@{k}"] += ndcg_at_k(
                ranked_passages, passage_grades, k
            )
            totals[f"passage_coverage@{k}"] += (
                math.fsum(coverage_values) / len(coverage_values)
            )
            totals[f"passage_complete_recall@{k}"] += (
                complete_count / len(relevant_passages)
            )
        totals["passage_mrr"] += reciprocal_rank(
            ranked_passages, relevant_passages
        )

    return {name: value / len(cases) for name, value in totals.items()}
