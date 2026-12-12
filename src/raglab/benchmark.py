"""Load a fixed benchmark and compare retrieval methods on the same cases."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from raglab.chunking import Chunk
from raglab.documents import Document
from raglab.evaluation import (
    EvaluationCase,
    PassageEvaluationCase,
    PassageJudgment,
    SourceEvaluationCase,
    evaluate_retriever,
)


def load_benchmark_cases(
    path: str | Path,
    chunks: Sequence[Chunk],
) -> list[EvaluationCase]:
    """Map benchmark source labels to the chunk IDs created from those sources."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark file must contain a 'cases' list")

    source_to_ids: dict[str, list[str]] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source")
        if source:
            source_to_ids.setdefault(source, []).append(chunk.id)

    cases: list[EvaluationCase] = []
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each benchmark case must be an object")
        query = item.get("query")
        relevant_sources = item.get("relevant_sources")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each case needs a non-empty query")
        if not isinstance(relevant_sources, dict) or not relevant_sources:
            raise ValueError("Each case needs a non-empty relevant_sources mapping")

        relevance: dict[str, int] = {}
        for source, grade in relevant_sources.items():
            if source not in source_to_ids:
                raise ValueError(f"Unknown relevant source in benchmark: {source}")
            if not isinstance(grade, int) or isinstance(grade, bool) or grade < 0:
                raise ValueError("Relevance grades must be non-negative integers")
            for chunk_id in source_to_ids[source]:
                relevance[chunk_id] = grade

        cases.append(EvaluationCase(query=query, relevance=relevance))

    if not cases:
        raise ValueError("Benchmark file contains no cases")
    return cases


def compare_retrievers(
    retrievers: Mapping[str, object],
    chunks: Sequence[Chunk],
    cases: Sequence[EvaluationCase],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, dict[str, float]]:
    """Index the same chunks and evaluate each named retriever on the same cases."""
    if not retrievers:
        raise ValueError("retrievers cannot be empty")

    results: dict[str, dict[str, float]] = {}
    for name, retriever in retrievers.items():
        if not name.strip():
            raise ValueError("retriever names cannot be empty")
        add_chunks = getattr(retriever, "add_chunks", None)
        if not callable(add_chunks):
            raise TypeError(f"Retriever '{name}' must provide add_chunks()")
        add_chunks(chunks)
        results[name] = evaluate_retriever(retriever, cases, ks=ks)
    return results


def format_comparison(results: Mapping[str, Mapping[str, float]]) -> str:
    """Format benchmark metrics as a compact terminal table."""
    if not results:
        raise ValueError("results cannot be empty")

    metric_names = list(next(iter(results.values())))
    name_width = max(len("Retriever"), *(len(name) for name in results))
    metric_widths = {
        metric: max(len(metric), *(len(f"{row[metric]:.3f}") for row in results.values()))
        for metric in metric_names
    }
    header = " | ".join(
        ["Retriever".ljust(name_width)]
        + [metric.ljust(metric_widths[metric]) for metric in metric_names]
    )
    separator = "-+-".join(
        ["-" * name_width] + ["-" * metric_widths[metric] for metric in metric_names]
    )
    rows = [
        " | ".join(
            [name.ljust(name_width)]
            + [f"{metrics[metric]:.3f}".rjust(metric_widths[metric]) for metric in metric_names]
        )
        for name, metrics in results.items()
    ]
    return "\n".join([header, separator, *rows])



def load_source_benchmark_cases(
    path: str | Path,
) -> list[SourceEvaluationCase]:
    """Load query relevance judgments without expanding sources into chunks."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark file must contain a 'cases' list")

    cases: list[SourceEvaluationCase] = []
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each benchmark case must be an object")
        query = item.get("query")
        relevance = item.get("relevant_sources")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each case needs a non-empty query")
        if not isinstance(relevance, dict) or not relevance:
            raise ValueError("Each case needs a non-empty relevant_sources mapping")
        cases.append(SourceEvaluationCase(query=query, relevance=relevance))

    if not cases:
        raise ValueError("Benchmark file contains no cases")
    return cases



def load_passage_benchmark_cases(
    path: str | Path,
    documents: Sequence[Document],
) -> list[PassageEvaluationCase]:
    """Resolve exact benchmark evidence text to offsets in normalized documents.

    Each passage text must occur exactly once in its declared source. This
    keeps annotations readable while ensuring evaluation uses stable offsets.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark file must contain a 'cases' list")

    document_texts = {
        document.metadata.get("source", ""): document.text
        for document in documents
        if document.metadata.get("source")
    }
    cases: list[PassageEvaluationCase] = []
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each benchmark case must be an object")
        query = item.get("query")
        annotations = item.get("relevant_passages")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each case needs a non-empty query")
        if not isinstance(annotations, list) or not annotations:
            raise ValueError(
                f"Case '{query}' needs a non-empty relevant_passages list"
            )

        passages: list[PassageJudgment] = []
        for annotation in annotations:
            if not isinstance(annotation, dict):
                raise ValueError("Each passage judgment must be an object")
            passage_id = annotation.get("id")
            source = annotation.get("source")
            text = annotation.get("text")
            grade = annotation.get("grade")
            if (
                not isinstance(passage_id, str) or not passage_id.strip()
                or not isinstance(source, str) or not source.strip()
                or not isinstance(text, str) or not text.strip()
            ):
                raise ValueError("Passage judgments need id, source, and exact text")
            if (
                not isinstance(grade, int) or isinstance(grade, bool) or grade < 0
            ):
                raise ValueError("Passage grades must be non-negative integers")
            if source not in document_texts:
                raise ValueError(f"Unknown passage source in benchmark: {source}")
            document_text = document_texts[source]
            start = document_text.find(text)
            if start < 0:
                raise ValueError(
                    f"Passage text was not found in source '{source}': {passage_id}"
                )
            if document_text.find(text, start + 1) >= 0:
                raise ValueError(
                    f"Passage text is ambiguous in source '{source}': {passage_id}"
                )
            passages.append(
                PassageJudgment(
                    id=passage_id,
                    source=source,
                    start_char=start,
                    end_char=start + len(text),
                    grade=grade,
                )
            )
        cases.append(PassageEvaluationCase(query=query, passages=tuple(passages)))

    if not cases:
        raise ValueError("Benchmark file contains no cases")
    return cases
