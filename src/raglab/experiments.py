"""Record retrieval experiments, per-query diagnostics, and local run history."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from raglab.evaluation import EvaluationCase, ndcg_at_k, reciprocal_rank, recall_at_k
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
