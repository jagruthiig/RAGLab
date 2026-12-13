"""Reliability audits for benchmark datasets and reported metrics."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _normalize_text(value: str) -> str:
    return " ".join(re.findall(r"\\w+", value.casefold()))


def audit_benchmark_reliability(path: str | Path) -> dict[str, Any]:
    """Return non-blocking warnings for duplicate, leaked, or inconsistent labels.

    Structural errors remain the responsibility of validate_benchmark_dataset.
    This audit highlights suspicious annotation patterns; it cannot establish
    that a human relevance judgment is semantically correct.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark file must contain a 'cases' list")
    cases = data["cases"]
    query_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    passage_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    warnings: list[dict[str, str]] = []
    for case in cases:
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("id", "<unknown>"))
        query = case.get("query")
        if isinstance(query, str) and query.strip():
            query_groups[_normalize_text(query)].append(case)
        sources = case.get("relevant_sources", {})
        passages = case.get("relevant_passages", [])
        if isinstance(sources, dict) and isinstance(passages, list):
            positive_passage_sources = {
                p.get("source") for p in passages
                if isinstance(p, dict) and isinstance(p.get("grade"), int)
                and not isinstance(p.get("grade"), bool) and p["grade"] > 0
            }
            positive_source_names = {
                source for source, grade in sources.items()
                if isinstance(grade, int) and not isinstance(grade, bool) and grade > 0
            }
            for source in sorted(positive_source_names - positive_passage_sources):
                warnings.append({"code": "source_without_positive_passage", "case_id": case_id,
                                 "message": f"Positive source '{source}' has no positive passage judgment."})
            for source in sorted(positive_passage_sources - positive_source_names):
                warnings.append({"code": "passage_source_not_relevant", "case_id": case_id,
                                 "message": f"Positive passage source '{source}' has no positive source grade."})
            for passage in passages:
                if isinstance(passage, dict) and isinstance(passage.get("text"), str):
                    normalized = _normalize_text(passage["text"])
                    if normalized:
                        passage_groups[normalized].append((case_id, str(passage.get("id", "<unknown>"))))

    duplicate_query_count = 0
    cross_split_leakage_count = 0
    for normalized, group in query_groups.items():
        if len(group) < 2:
            continue
        duplicate_query_count += 1
        splits = {str(case.get("split")) for case in group}
        ids = ", ".join(str(case.get("id", "<unknown>")) for case in group)
        if len(splits) > 1:
            cross_split_leakage_count += 1
            warnings.append({"code": "query_split_leakage", "case_id": ids,
                             "message": "Equivalent query text appears across data splits; keep related cases in one split."})
        else:
            warnings.append({"code": "duplicate_query", "case_id": ids,
                             "message": "Equivalent query text is repeated within the same split."})
    duplicate_passage_count = 0
    for group in passage_groups.values():
        unique_cases = {case_id for case_id, _ in group}
        if len(unique_cases) > 1:
            duplicate_passage_count += 1
            ids = ", ".join(f"{case_id}:{passage_id}" for case_id, passage_id in group)
            warnings.append({"code": "reused_passage_judgment", "case_id": ids,
                             "message": "The same normalized evidence text is labelled for multiple cases; review whether this is intentional."})

    return {
        "case_count": len(cases),
        "warning_count": len(warnings),
        "duplicate_query_groups": duplicate_query_count,
        "cross_split_query_leakage_groups": cross_split_leakage_count,
        "reused_passage_groups": duplicate_passage_count,
        "warnings": warnings,
        "interpretation": "Warnings identify patterns for human review; they do not prove labels are wrong or detect semantic errors.",
    }


def audit_metric_record(metrics: object) -> dict[str, Any]:
    """Check metric values for finiteness and expected domains without imputing missing data."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a dictionary")
    warnings: list[dict[str, str]] = []
    missing: list[str] = []
    for name, value in metrics.items():
        if value is None:
            missing.append(name)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            warnings.append({"metric": name, "issue": "non_finite_or_non_numeric"})
            continue
        number = float(value)
        if name.startswith(("recall@", "ndcg@", "passage_coverage@", "passage_complete_recall@", "source_recall@")) or name.endswith(("_rate", "_precision", "_recall", "_f1", "_accuracy")):
            if not 0.0 <= number <= 1.0:
                warnings.append({"metric": name, "issue": "expected_value_between_0_and_1"})
        if ("latency" in name or "cost" in name or "tokens" in name) and number < 0:
            warnings.append({"metric": name, "issue": "negative_operational_value"})
    return {"metric_count": len(metrics), "missing_metrics": sorted(missing),
            "warning_count": len(warnings), "warnings": warnings,
            "note": "Missing values remain missing; no zero imputation is performed."}
