"""Combine retrieval, generation, and reviewed trace evidence into one report."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any


def _configuration(record: Mapping[str, Any]) -> dict[str, Any]:
    value = record.get("configuration", record.get("config", {}))
    return dict(value) if isinstance(value, Mapping) else {}


def _signature(config: Mapping[str, Any]) -> str:
    # Compare only fields shared by the retrieval and generation benchmark APIs.
    selected = {
        key: config[key]
        for key in ("strategy", "top_k", "rerank")
        if key in config
    }
    return json.dumps(selected, sort_keys=True, separators=(",", ":"), default=str)


def _read_json_records(directory: str | Path) -> list[dict[str, Any]]:
    root = Path(directory)
    if not root.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def build_unified_report(
    retrieval_records: Sequence[Mapping[str, Any]],
    generation_records: Sequence[Mapping[str, Any]],
    trace_records: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    """Join compatible configuration summaries without conflating datasets.

    Retrieval and answer benchmarks remain separate metric sections because
    they may use different question sets and relevance labels. Trace reviews
    are attached only when their recorded retrieval configuration matches.
    """
    groups: dict[str, dict[str, Any]] = {}

    def group_for(config: Mapping[str, Any]) -> dict[str, Any]:
        signature = _signature(config)
        if signature not in groups:
            groups[signature] = {
                "configuration": dict(config),
                "retrieval_runs": [],
                "generation_runs": [],
                "evaluated_trace_count": 0,
                "reviewed_answer_relevance_f1": [],
                "reviewed_faithfulness": [],
                "reviewed_cost_per_supported_claim_usd": [],
            }
        return groups[signature]

    for record in retrieval_records:
        if not isinstance(record, Mapping):
            continue
        group_for(_configuration(record))["retrieval_runs"].append({
            "run_id": record.get("run_id"),
            "name": record.get("name"),
            "created_at": record.get("created_at"),
            "metrics": dict(record.get("metrics", {}))
            if isinstance(record.get("metrics"), Mapping) else {},
            "question_count": len(record.get("query_results", []))
            if isinstance(record.get("query_results"), list) else None,
        })

    for record in generation_records:
        if not isinstance(record, Mapping):
            continue
        group_for(_configuration(record))["generation_runs"].append({
            "run_id": record.get("run_id"),
            "name": record.get("name"),
            "benchmark_id": record.get("benchmark_id"),
            "created_at": record.get("created_at"),
            "metrics": dict(record.get("metrics", {}))
            if isinstance(record.get("metrics"), Mapping) else {},
            "question_count": record.get("question_count"),
        })

    for record in trace_records:
        if not isinstance(record, Mapping):
            continue
        evaluation = record.get("answer_evaluation")
        if not isinstance(evaluation, Mapping):
            continue
        group = group_for(_configuration(record))
        group["evaluated_trace_count"] += 1
        relevance = evaluation.get("answer_relevance")
        if isinstance(relevance, Mapping):
            value = _finite_number(relevance.get("f1"))
            if value is not None and 0 <= value <= 1:
                group["reviewed_answer_relevance_f1"].append(value)
        grounding = evaluation.get("claim_grounding")
        if isinstance(grounding, Mapping):
            value = _finite_number(grounding.get("faithfulness"))
            if value is not None and 0 <= value <= 1:
                group["reviewed_faithfulness"].append(value)
        value = _finite_number(evaluation.get("cost_per_supported_claim_usd"))
        if value is not None and value >= 0:
            group["reviewed_cost_per_supported_claim_usd"].append(value)

    rows = []
    for group in groups.values():
        for field in (
            "reviewed_answer_relevance_f1",
            "reviewed_faithfulness",
            "reviewed_cost_per_supported_claim_usd",
        ):
            values = group.pop(field)
            group[field.replace("reviewed_", "mean_reviewed_")] = (
                fmean(values) if values else None
            )
            group[field.replace("reviewed_", "reviewed_") + "_observations"] = len(values)
        group["retrieval_run_count"] = len(group["retrieval_runs"])
        group["generation_run_count"] = len(group["generation_runs"])
        rows.append(group)

    rows.sort(key=lambda row: (
        str(row["configuration"].get("strategy", "")),
        str(row["configuration"].get("top_k", "")),
        bool(row["configuration"].get("rerank", False)),
    ))
    return {
        "configurations": rows,
        "configuration_count": len(rows),
        "retrieval_run_count": sum(row["retrieval_run_count"] for row in rows),
        "generation_run_count": sum(row["generation_run_count"] for row in rows),
        "evaluated_trace_count": sum(row["evaluated_trace_count"] for row in rows),
        "interpretation_notes": [
            "Retrieval and generation metrics are displayed in separate sections because their benchmark questions and labels may differ.",
            "Configurations are matched on strategy, top_k, and rerank; other settings may still differ and should be checked in the saved run records.",
            "Reviewed faithfulness is based only on manually supplied claim assessments; it is not an automatic semantic judge score.",
            "Compare runs on the same benchmark split and repeat measurements before making production decisions.",
        ],
    }
