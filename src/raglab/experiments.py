"""Record retrieval experiments, per-query diagnostics, and local run history."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from raglab.evaluation import (
    EvaluationCase,
    PassageEvaluationCase,
    SourceEvaluationCase,
    ndcg_at_k,
    reciprocal_rank,
    recall_at_k,
)
from raglab.vector_store import SearchResult


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Retrieval output and metrics for one benchmark question."""

    query: str
    latency_ms: float
    retrieved: tuple[dict[str, object], ...]
    relevant_chunk_ids: tuple[str, ...]
    found_relevant_chunk_ids: tuple[str, ...]
    missed_relevant_chunk_ids: tuple[str, ...]
    metrics: Mapping[str, float]
    failure_categories: tuple[str, ...] = ()
    diagnostic_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """A reproducible record of one retrieval run."""

    run_id: str
    name: str
    created_at: str
    config: Mapping[str, object]
    metrics: Mapping[str, float]
    query_results: tuple[QueryResult, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation."""
        return asdict(self)


def run_experiment(
    name: str,
    retriever: object,
    cases: Sequence[EvaluationCase],
    *,
    ks: Sequence[int] = (1, 3, 5),
    config: Mapping[str, object] | None = None,
) -> ExperimentResult:
    """Evaluate an already-indexed retriever and capture per-query diagnostics."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if not cases:
        raise ValueError("cases must contain at least one evaluation case")
    if not ks or any(not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in ks):
        raise ValueError("ks must contain positive integers")
    if len(set(ks)) != len(ks):
        raise ValueError("ks must contain unique values")

    retrieve = getattr(retriever, "retrieve", None)
    if not callable(retrieve):
        raise TypeError("retriever must provide retrieve()")

    ordered_ks = tuple(sorted(ks))
    max_k = ordered_ks[-1]
    query_results: list[QueryResult] = []
    totals = {f"recall@{k}": 0.0 for k in ordered_ks}
    totals.update({f"ndcg@{k}": 0.0 for k in ordered_ks})
    totals["mrr"] = 0.0
    latencies: list[float] = []

    for case in cases:
        started = perf_counter()
        results: list[SearchResult] = retrieve(case.query, top_k=max_k)
        latency_ms = (perf_counter() - started) * 1000
        latencies.append(latency_ms)

        retrieved_ids = [result.chunk.id for result in results]
        relevant_ids = {
            chunk_id for chunk_id, grade in case.relevance.items() if grade > 0
        }
        found_ids = [chunk_id for chunk_id in relevant_ids if chunk_id in retrieved_ids]
        missed_ids = sorted(relevant_ids - set(retrieved_ids))
        query_metrics: dict[str, float] = {}

        for k in ordered_ks:
            query_metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
            query_metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, case.relevance, k)
            totals[f"recall@{k}"] += query_metrics[f"recall@{k}"]
            totals[f"ndcg@{k}"] += query_metrics[f"ndcg@{k}"]

        query_metrics["mrr"] = reciprocal_rank(retrieved_ids, relevant_ids)
        totals["mrr"] += query_metrics["mrr"]

        retrieved_details = tuple(
            {
                "rank": rank,
                "chunk_id": result.chunk.id,
                "source": result.chunk.metadata.get("source", ""),
                "score": float(result.score),
                "text": result.chunk.text,
                "start_char": result.chunk.start_char,
                "end_char": result.chunk.end_char,
            }
            for rank, result in enumerate(results, start=1)
        )
        query_results.append(
            QueryResult(
                query=case.query,
                latency_ms=latency_ms,
                retrieved=retrieved_details,
                relevant_chunk_ids=tuple(sorted(relevant_ids)),
                found_relevant_chunk_ids=tuple(sorted(found_ids)),
                missed_relevant_chunk_ids=tuple(missed_ids),
                metrics=query_metrics,
            )
        )

    count = len(cases)
    averaged = {key: value / count for key, value in totals.items()}
    averaged["mean_latency_ms"] = math.fsum(latencies) / count
    averaged["total_latency_ms"] = math.fsum(latencies)

    return ExperimentResult(
        run_id=uuid.uuid4().hex,
        name=name,
        created_at=datetime.now(timezone.utc).isoformat(),
        config=dict(config or {}),
        metrics=averaged,
        query_results=tuple(query_results),
    )


def save_experiment(result: ExperimentResult, directory: str | Path) -> Path:
    """Write one experiment as an indented JSON file and return its path."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result.run_id}.json"
    output_path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_experiment_history(directory: str | Path) -> list[dict[str, object]]:
    """Load saved experiment records in chronological filename-independent order."""
    input_dir = Path(directory)
    if not input_dir.exists():
        return []

    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in input_dir.glob("*.json")
        if path.is_file()
    ]
    return sorted(records, key=lambda record: record.get("created_at", ""))



def diagnose_experiment(
    result: ExperimentResult,
    source_cases: Sequence[SourceEvaluationCase],
    passage_cases: Sequence[PassageEvaluationCase],
) -> ExperimentResult:
    """Attach interpretable per-query failure categories to an experiment.

    The diagnostic rules are deterministic heuristics based on benchmark
    labels and the ranked chunks. They describe observed retrieval behavior;
    they do not infer the retriever's internal cause.
    """
    source_by_query = {case.query: case for case in source_cases}
    passage_by_query = {case.query: case for case in passage_cases}
    diagnosed: list[QueryResult] = []

    for query_result in result.query_results:
        source_case = source_by_query.get(query_result.query)
        passage_case = passage_by_query.get(query_result.query)
        retrieved = query_result.retrieved
        retrieved_sources = [
            str(item.get("source", "")) for item in retrieved
            if item.get("source")
        ]
        relevant_sources = (
            {source for source, grade in source_case.relevance.items() if grade > 0}
            if source_case else set()
        )
        first_relevant_source_rank = next(
            (
                rank for rank, item in enumerate(retrieved, start=1)
                if item.get("source") in relevant_sources
            ),
            None,
        )

        first_passage_rank: int | None = None
        matched_passages: list[str] = []
        if passage_case:
            for rank, item in enumerate(retrieved, start=1):
                source = str(item.get("source", ""))
                start = item.get("start_char")
                end = item.get("end_char")
                if not isinstance(start, int) or not isinstance(end, int):
                    continue
                for passage in passage_case.passages:
                    if (
                        passage.grade > 0
                        and passage.source == source
                        and start < passage.end_char
                        and end > passage.start_char
                    ):
                        if passage.id not in matched_passages:
                            matched_passages.append(passage.id)
                            if first_passage_rank is None:
                                first_passage_rank = rank

        categories: list[str] = []
        notes: list[str] = []
        if first_relevant_source_rank is None:
            categories.append("relevant_source_not_retrieved")
            notes.append("No retrieved chunk came from a source judged relevant.")
        elif first_passage_rank is None:
            categories.append("right_source_wrong_passage")
            notes.append(
                "A relevant source was retrieved, but no retrieved chunk overlapped "
                "a judged evidence passage."
            )
        elif first_passage_rank > 1:
            categories.append("relevant_passage_ranked_low")
            notes.append(
                f"The first chunk overlapping judged evidence appeared at rank "
                f"{first_passage_rank}, not rank 1."
            )
        else:
            categories.append("evidence_retrieved_at_rank_1")
            notes.append("A chunk overlapping judged evidence appeared at rank 1.")

        unique_sources = len(set(retrieved_sources))
        repeated_source_count = len(retrieved_sources) - unique_sources
        if repeated_source_count >= 2:
            categories.append("repeated_source_dominance")
            notes.append(
                f"{len(retrieved_sources)} retrieved chunks came from only "
                f"{unique_sources} unique sources."
            )

        normalized_texts = [
            " ".join(str(item.get("text", "")).casefold().split())
            for item in retrieved
        ]
        nonempty_texts = [text for text in normalized_texts if text]
        if len(nonempty_texts) - len(set(nonempty_texts)) >= 1:
            categories.append("exact_duplicate_chunk_content")
            notes.append(
                "At least two retrieved chunks contain identical normalized text."
            )

        diagnosed.append(
            replace(
                query_result,
                failure_categories=tuple(categories),
                diagnostic_notes=tuple(notes),
            )
        )

    category_counts: dict[str, int] = {}
    for query_result in diagnosed:
        for category in query_result.failure_categories:
            category_counts[category] = category_counts.get(category, 0) + 1
    diagnostic_rates = {
        f"diagnostic_{category}_rate": count / len(diagnosed)
        for category, count in category_counts.items()
    }
    return replace(
        result,
        metrics={**result.metrics, **diagnostic_rates},
        query_results=tuple(diagnosed),
    )
