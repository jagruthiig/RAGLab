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


"""Multi-objective recommendations from the unified RAG experiment report."""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import fmean
from typing import Any


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _mean_metric(runs: object, metric: str) -> float | None:
    if not isinstance(runs, list):
        return None
    values = []
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        metrics = run.get("metrics")
        value = _number(metrics.get(metric)) if isinstance(metrics, Mapping) else None
        if value is not None:
            values.append(value)
    return fmean(values) if values else None


def recommend_complete_configurations(
    report: Mapping[str, Any], *,
    quality_metric: str = "answer_relevance_f1_mean",
    min_retrieval_quality: float | None = None,
    min_answer_quality: float | None = None,
    min_reviewed_faithfulness: float | None = None,
    max_mean_latency_ms: float | None = None,
    max_cost_per_question_usd: float | None = None,
) -> dict[str, object]:
    """Filter comparable report rows and expose a multi-objective Pareto set.

    The chosen quality metric is maximized. Latency and per-question generation
    cost are minimized. Optional thresholds are hard constraints, not hidden
    weights. Missing evidence never satisfies a requested threshold.
    """
    thresholds = {
        "min_retrieval_quality": min_retrieval_quality,
        "min_answer_quality": min_answer_quality,
        "min_reviewed_faithfulness": min_reviewed_faithfulness,
        "max_mean_latency_ms": max_mean_latency_ms,
        "max_cost_per_question_usd": max_cost_per_question_usd,
    }
    for name, value in thresholds.items():
        if value is not None:
            number = _number(value)
            if number is None or number < 0 or (name == "max_mean_latency_ms" and number == 0):
                raise ValueError(f"{name} must be a finite non-negative number (latency must be positive)")
            if "quality" in name or "faithfulness" in name:
                if number > 1:
                    raise ValueError(f"{name} must be between 0 and 1")
    if not isinstance(quality_metric, str) or not quality_metric.strip():
        raise ValueError("quality_metric must be a non-empty string")

    eligible = []
    exclusions: dict[str, int] = {}
    for row in report.get("configurations", []):
        if not isinstance(row, Mapping):
            continue
        retrieval = _mean_metric(row.get("retrieval_runs"), "passage_coverage@3")
        if retrieval is None:
            retrieval = _mean_metric(row.get("retrieval_runs"), "recall@3")
        answer = _mean_metric(row.get("generation_runs"), quality_metric)
        faithfulness = _number(row.get("mean_reviewed_faithfulness"))
        # Generation records report total cost; normalize by the number of
        # evaluated questions to make configurations of different sizes comparable.
        cost_values = []
        latency_values = []
        for run in (row.get("generation_runs", []) if isinstance(row.get("generation_runs"), list) else []):
            metrics = run.get("metrics", {}) if isinstance(run, Mapping) else {}
            count = _number(run.get("question_count")) if isinstance(run, Mapping) else None
            total_cost = _number(metrics.get("estimated_generation_cost_usd")) if isinstance(metrics, Mapping) else None
            if count and count > 0 and total_cost is not None:
                cost_values.append(total_cost / count)
            latency = _number(metrics.get("mean_latency_ms")) if isinstance(metrics, Mapping) else None
            if latency is not None:
                latency_values.append(latency)
        # Reviewed traces are useful operational evidence, but their latency/cost
        # is not silently mixed with benchmark latency/cost.
        latency = fmean(latency_values) if latency_values else None
        cost = fmean(cost_values) if cost_values else None
        candidate = {
            "configuration": dict(row.get("configuration", {})),
            "retrieval_quality": retrieval,
            "answer_quality": answer,
            "reviewed_faithfulness": faithfulness,
            "mean_latency_ms": latency,
            "cost_per_question_usd": cost,
            "retrieval_run_count": row.get("retrieval_run_count", 0),
            "generation_run_count": row.get("generation_run_count", 0),
            "evaluated_trace_count": row.get("evaluated_trace_count", 0),
        }
        score = answer if quality_metric.startswith("answer_") else retrieval
        if score is None:
            exclusions["missing_selected_quality_metric"] = exclusions.get("missing_selected_quality_metric", 0) + 1
            continue
        candidate["selected_quality"] = score
        checks = [
            ("min_retrieval_quality", retrieval, min_retrieval_quality, lambda x, y: x >= y),
            ("min_answer_quality", answer, min_answer_quality, lambda x, y: x >= y),
            ("min_reviewed_faithfulness", faithfulness, min_reviewed_faithfulness, lambda x, y: x >= y),
            ("max_mean_latency_ms", latency, max_mean_latency_ms, lambda x, y: x <= y),
            ("max_cost_per_question_usd", cost, max_cost_per_question_usd, lambda x, y: x <= y),
        ]
        failed = [name for name, actual, limit, compare in checks if limit is not None and (actual is None or not compare(actual, limit))]
        if failed:
            for name in failed:
                exclusions[name] = exclusions.get(name, 0) + 1
            continue
        eligible.append(candidate)

    # Only compare dimensions observed for every candidate in this shortlist.
    dimensions = ["selected_quality", "mean_latency_ms", "cost_per_question_usd"]
    dimensions = [key for key in dimensions if eligible and all(item[key] is not None for item in eligible)]
    def dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
        if not dimensions:
            return False
        no_worse = all(
            left[key] >= right[key] if key == "selected_quality" else left[key] <= right[key]
            for key in dimensions
        )
        better = any(
            left[key] > right[key] if key == "selected_quality" else left[key] < right[key]
            for key in dimensions
        )
        return no_worse and better

    frontier = [item for item in eligible if not any(dominates(other, item) for other in eligible if other is not item)]
    eligible.sort(key=lambda item: (-item["selected_quality"], item["mean_latency_ms"] if item["mean_latency_ms"] is not None else math.inf))
    return {
        "quality_metric": quality_metric,
        "eligible_configurations": len(eligible),
        "configurations": eligible,
        "pareto_frontier": frontier,
        "optimization_dimensions": dimensions,
        "exclusions": exclusions,
        "note": (
            "Thresholds are hard constraints. The Pareto frontier maximizes the selected quality metric "
            "and minimizes latency and cost only where those measurements exist for every eligible row. "
            "Missing evidence is not treated as zero or as a pass. Reviewed faithfulness is human-labelled; "
            "lexical answer relevance and citation validity do not establish semantic correctness. "
            "Only compare runs on matching datasets, corpus, generator, prompt, and runtime conditions."
        ),
    }
