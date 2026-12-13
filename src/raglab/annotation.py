"""Human annotation templates and inter-annotator agreement checks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def create_annotation_template(
    benchmark_path: str | Path,
    document_paths: list[str],
    output_path: str | Path,
) -> dict[str, Any]:
    """Create an independent annotation file without changing benchmark labels."""
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    if not isinstance(benchmark, dict) or not isinstance(benchmark.get("cases"), list):
        raise ValueError("Benchmark must contain a cases list")
    cases = []
    for item in benchmark["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Every benchmark case must be an object")
        cases.append({
            "case_id": item.get("id"),
            "query": item.get("query"),
            "split": item.get("split"),
            "difficulty": item.get("difficulty"),
            "query_type": item.get("query_type"),
            "source_candidates": sorted(set(document_paths)),
            "source_judgments": [],
            "passage_judgments": [],
            "claim_judgments": [],
            "comments": "",
        })
    template = {
        "schema_version": "1.0",
        "instructions": {
            "source_grade": "Use 0=not relevant, 1=slightly, 2=relevant, 3=highly relevant.",
            "passage_grade": "Add exact evidence text copied from its source; use grades 0 through 3.",
            "independence": "Annotators should label independently before discussion.",
            "test_split": "Do not inspect or tune against held-out test labels during development.",
        },
        "annotations": [],
        "tasks": cases,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    return {"task_count": len(cases), "output_path": str(target)}


def validate_annotation_file(
    annotation_path: str | Path,
    benchmark_path: str | Path,
    document_texts: dict[str, str],
) -> dict[str, Any]:
    """Validate annotator records and summarize agreement on overlapping labels."""
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    valid_cases = {item["id"]: item for item in benchmark.get("cases", []) if isinstance(item, dict)}
    records = data.get("annotations") if isinstance(data, dict) else None
    if not isinstance(records, list):
        raise ValueError("Annotation file must contain an annotations list")
    seen: set[tuple[str, str]] = set()
    source_labels: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    passage_labels: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each annotation must be an object")
        case_id, annotator = record.get("case_id"), record.get("annotator_id")
        if case_id not in valid_cases:
            raise ValueError(f"Unknown benchmark case: {case_id}")
        if not isinstance(annotator, str) or not annotator.strip():
            raise ValueError(f"Annotation for '{case_id}' needs annotator_id")
        identity = (case_id, annotator)
        if identity in seen:
            raise ValueError(f"Duplicate annotation for case '{case_id}' and annotator '{annotator}'")
        seen.add(identity)
        sources = record.get("source_judgments", [])
        passages = record.get("passage_judgments", [])
        claims = record.get("claim_judgments", [])
        if not isinstance(sources, list) or not isinstance(passages, list) or not isinstance(claims, list):
            raise ValueError(f"Judgments for '{case_id}' must be lists")
        seen_sources: set[str] = set()
        for item in sources:
            if not isinstance(item, dict):
                raise ValueError("Source judgments must be objects")
            source, grade = item.get("source"), item.get("grade")
            if source not in document_texts:
                raise ValueError(f"Unknown source in annotation: {source}")
            if source in seen_sources:
                raise ValueError(f"Duplicate source judgment for '{case_id}': {source}")
            if not isinstance(grade, int) or isinstance(grade, bool) or grade not in range(4):
                raise ValueError("Source grades must be integers from 0 to 3")
            seen_sources.add(source)
            source_labels[(case_id, source)][annotator] = grade
        seen_passages: set[str] = set()
        for item in passages:
            if not isinstance(item, dict):
                raise ValueError("Passage judgments must be objects")
            passage_id, source, text, grade = (
                item.get("passage_id"), item.get("source"), item.get("text"), item.get("grade")
            )
            if not isinstance(passage_id, str) or not passage_id.strip() or passage_id in seen_passages:
                raise ValueError(f"Passage IDs for '{case_id}' must be unique and non-empty")
            seen_passages.add(passage_id)
            if source not in document_texts or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Passage '{passage_id}' needs a known source and exact text")
            start = document_texts[source].find(text)
            if start < 0 or document_texts[source].find(text, start + 1) >= 0:
                raise ValueError(f"Passage '{passage_id}' must occur exactly once in '{source}'")
            if not isinstance(grade, int) or isinstance(grade, bool) or grade not in range(4):
                raise ValueError("Passage grades must be integers from 0 to 3")
            passage_labels[(case_id, passage_id)][annotator] = grade
        seen_claims: set[str] = set()
        for item in claims:
            if not isinstance(item, dict):
                raise ValueError("Claim judgments must be objects")
            claim_id = item.get("claim_id")
            claim_text = item.get("claim")
            verdict = item.get("verdict")
            evidence_ids = item.get("evidence_ids", [])
            if not isinstance(claim_id, str) or not claim_id.strip() or claim_id in seen_claims:
                raise ValueError(f"Claim IDs for '{case_id}' must be unique and non-empty")
            seen_claims.add(claim_id)
            if not isinstance(claim_text, str) or not claim_text.strip():
                raise ValueError(f"Claim '{claim_id}' needs claim text")
            if verdict not in {"supported", "contradicted", "insufficient"}:
                raise ValueError(f"Claim '{claim_id}' has an invalid verdict")
            if not isinstance(evidence_ids, list) or any(not isinstance(value, str) or not value.strip() for value in evidence_ids):
                raise ValueError(f"Claim '{claim_id}' evidence_ids must be non-empty strings")

    def agreement(groups: dict[tuple[str, str], dict[str, int]]) -> dict[str, Any]:
        observed: list[tuple[int, int]] = []
        for labels in groups.values():
            annotators = sorted(labels)
            for i, left in enumerate(annotators):
                for right in annotators[i + 1:]:
                    observed.append((labels[left], labels[right]))
        if not observed:
            return {"overlapping_label_pairs": 0, "exact_agreement": None, "cohen_kappa": None}
        exact = sum(left == right for left, right in observed) / len(observed)
        left_counts = Counter(left for left, _ in observed)
        right_counts = Counter(right for _, right in observed)
        total = len(observed)
        expected = sum(left_counts[label] * right_counts[label] for label in range(4)) / (total * total)
        kappa = (exact - expected) / (1 - expected) if expected < 1 else (1.0 if exact == 1 else 0.0)
        return {"overlapping_label_pairs": total, "exact_agreement": exact, "cohen_kappa": kappa}

    return {
        "annotation_count": len(records),
        "annotator_count": len({record["annotator_id"] for record in records}),
        "case_count_annotated": len({record["case_id"] for record in records}),
        "source_agreement": agreement(source_labels),
        "passage_agreement": agreement(passage_labels),
        "note": "Agreement is computed only on overlapping labels. Cohen's kappa here treats ordinal grades as nominal categories; it does not measure annotation validity.",
    }
