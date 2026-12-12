"""Rank saved retrieval configurations using transparent quality/latency criteria."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def recommend_configurations(
    records: Sequence[Mapping[str, Any]],
    *,
    quality_metric: str = "passage_coverage@3",
    max_latency_ms: float | None = None,
) -> dict[str, object]:
    """Summarize best-quality, fastest, and Pareto-efficient saved runs.

    Quality is maximized and mean retrieval latency is minimized. The function
    does not combine them into an arbitrary weighted score. Comparisons are
    observational and are most meaningful when runs share a benchmark and
    comparable evaluation settings.
    """
    if not isinstance(quality_metric, str) or not quality_metric.strip():
        raise ValueError("quality_metric must be a non-empty string")
    if max_latency_ms is not None and (
        isinstance(max_latency_ms, bool)
        or not isinstance(max_latency_ms, (int, float))
        or max_latency_ms <= 0
    ):
        raise ValueError("max_latency_ms must be a positive number")

    candidates: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        metrics = record.get("metrics", {})
        if not isinstance(metrics, Mapping):
            continue
        quality = metrics.get(quality_metric)
        latency = metrics.get("mean_latency_ms")
        if (
            isinstance(quality, bool) or not isinstance(quality, (int, float))
            or isinstance(latency, bool) or not isinstance(latency, (int, float))
        ):
            continue
        if (
            not math.isfinite(float(quality))
            or not math.isfinite(float(latency))
            or not 0 <= quality <= 1
            or latency < 0
        ):
            continue
        if max_latency_ms is not None and latency > max_latency_ms:
            continue
        candidates.append({
            "run_id": record.get("run_id"),
            "name": record.get("name"),
            "config": record.get("config", {}),
            "quality": float(quality),
            "mean_latency_ms": float(latency),
        })

    if not candidates:
        return {
            "quality_metric": quality_metric,
            "eligible_runs": 0,
            "best_quality": None,
            "fastest": None,
            "pareto_frontier": [],
            "note": (
                "No saved runs have both the requested quality metric and mean_latency_ms "
                "within the selected latency limit."
            ),
        }

    candidates.sort(key=lambda item: (
        -item["quality"], item["mean_latency_ms"], str(item["run_id"] or "")
    ))
    best_quality = candidates[0]
    fastest = min(candidates, key=lambda item: (
        item["mean_latency_ms"], -item["quality"], str(item["run_id"] or "")
    ))

    frontier = []
    for candidate in candidates:
        dominated = any(
            other["quality"] >= candidate["quality"]
            and other["mean_latency_ms"] <= candidate["mean_latency_ms"]
            and (
                other["quality"] > candidate["quality"]
                or other["mean_latency_ms"] < candidate["mean_latency_ms"]
            )
            for other in candidates
        )
        if not dominated:
            frontier.append(candidate)

    strategies = {
        item["config"].get("strategy")
        for item in candidates
        if isinstance(item.get("config"), Mapping)
        and item["config"].get("strategy") is not None
    }
    note = (
        "Quality and latency are shown separately; no weighted score is used. "
        "The Pareto frontier contains runs where neither quality nor latency can "
        "improve without worsening the other."
    )
    if len(strategies) > 1:
        note += (
            " These runs use different retrieval strategies, so treat the ranking "
            "as a broad comparison and confirm with controlled, strategy-specific runs."
        )
    note += (
        " Use runs from the same benchmark and compare repeated measurements before "
        "choosing a production setting."
    )
    return {
        "quality_metric": quality_metric,
        "eligible_runs": len(candidates),
        "best_quality": best_quality,
        "fastest": fastest,
        "pareto_frontier": frontier,
        "note": note,
    }
