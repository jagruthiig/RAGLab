"""Summarize cost, latency, and observable answer-quality trade-offs."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean, median
from typing import Any


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def analyze_trace_tradeoffs(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    """Group traces by recorded retrieval/model configuration.

    Quality fields are operational signals (citation presence, abstention,
    and diagnostic status), not semantic answer correctness.
    """
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if not isinstance(record, Mapping):
            continue
        configuration = record.get("configuration", {})
        usage = record.get("generation_usage")
        model = usage.get("model") if isinstance(usage, Mapping) else None
        key = json.dumps(
            {"configuration": configuration, "model": model},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        groups[key].append(record)

    summaries: list[dict[str, object]] = []
    for key, rows in groups.items():
        latencies = [
            value for row in rows
            if (value := _number(row.get("latency_ms"))) is not None
        ]
        costs: list[float] = []
        prompt_tokens: list[int] = []
        completion_tokens: list[int] = []
        citation_counts: list[int] = []
        diagnostic_healthy: list[bool] = []
        abstentions = 0
        abstention_observations = 0
        successful = 0
        failed = 0
        for row in rows:
            if row.get("status") == "error":
                failed += 1
            elif row.get("status") == "success":
                successful += 1
            if isinstance(row.get("abstained"), bool):
                abstention_observations += 1
                if row["abstained"]:
                    abstentions += 1
            citations = row.get("citation_count")
            if isinstance(citations, int) and not isinstance(citations, bool) and citations >= 0:
                citation_counts.append(citations)
            diagnostics = row.get("diagnostics")
            if isinstance(diagnostics, Mapping) and isinstance(diagnostics.get("status"), str):
                diagnostic_healthy.append(diagnostics["status"] == "healthy")
            usage = row.get("generation_usage")
            if not isinstance(usage, Mapping):
                continue
            cost = _number(usage.get("estimated_cost_usd"))
            if cost is not None:
                costs.append(cost)
            for field, target in (
                ("prompt_tokens", prompt_tokens),
                ("completion_tokens", completion_tokens),
            ):
                value = usage.get(field)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    target.append(value)

        summaries.append({
            "configuration": json.loads(key),
            "trace_count": len(rows),
            "successful_traces": successful,
            "failed_traces": failed,
            "mean_latency_ms": mean(latencies) if latencies else None,
            "median_latency_ms": median(latencies) if latencies else None,
            "mean_estimated_cost_usd": mean(costs) if costs else None,
            "total_estimated_cost_usd": sum(costs) if costs else None,
            "traces_with_cost": len(costs),
            "mean_prompt_tokens": mean(prompt_tokens) if prompt_tokens else None,
            "mean_completion_tokens": mean(completion_tokens) if completion_tokens else None,
            "citation_rate": (
                sum(count > 0 for count in citation_counts) / len(citation_counts)
                if citation_counts else None
            ),
            "mean_citations": mean(citation_counts) if citation_counts else None,
            "abstention_rate": (
                abstentions / abstention_observations
                if abstention_observations else None
            ),
            "diagnostic_healthy_rate": (
                sum(diagnostic_healthy) / len(diagnostic_healthy)
                if diagnostic_healthy else None
            ),
        })
    summaries.sort(
        key=lambda item: (
            item["mean_estimated_cost_usd"] is None,
            item["mean_estimated_cost_usd"] or 0.0,
            item["mean_latency_ms"] is None,
            item["mean_latency_ms"] or 0.0,
        )
    )
    return {
        "groups": summaries,
        "group_count": len(summaries),
        "note": (
            "Citation presence and diagnostic status are operational signals, "
            "not semantic answer-quality judgments. Cost is omitted when provider "
            "usage or configured pricing is unavailable. Compare groups only when "
            "they were run on the same questions and comparable documents."
        ),
    }
