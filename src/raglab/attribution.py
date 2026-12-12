"""Compare experiment runs and summarize observed configuration associations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def attribute_experiment_changes(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, object]:
    """Describe configuration changes alongside same-query outcome changes.

    This is observational attribution, not causal inference. The runs may
    differ in more than one setting, and benchmark labels are imperfect.
    """
    first_config = first.get("config", {})
    second_config = second.get("config", {})
    if not isinstance(first_config, Mapping) or not isinstance(second_config, Mapping):
        raise ValueError("experiment configs must be objects")

    config_keys = sorted(first_config.keys() | second_config.keys())
    config_changes = [
        {"parameter": key, "first": first_config.get(key), "second": second_config.get(key)}
        for key in config_keys
        if first_config.get(key) != second_config.get(key)
    ]

    def rows(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        values = record.get("query_results", [])
        if not isinstance(values, list):
            return {}
        return {
            row["query"]: row
            for row in values
            if isinstance(row, Mapping) and isinstance(row.get("query"), str)
        }

    first_rows, second_rows = rows(first), rows(second)
    comparisons: list[dict[str, object]] = []
    for query in sorted(first_rows.keys() & second_rows.keys()):
        left, right = first_rows[query], second_rows[query]
        left_metrics = left.get("metrics", {})
        right_metrics = right.get("metrics", {})
        if not isinstance(left_metrics, Mapping):
            left_metrics = {}
        if not isinstance(right_metrics, Mapping):
            right_metrics = {}
        shared_metrics = sorted(left_metrics.keys() & right_metrics.keys())
        metric_deltas = {
            key: right_metrics[key] - left_metrics[key]
            for key in shared_metrics
            if isinstance(left_metrics[key], (int, float))
            and not isinstance(left_metrics[key], bool)
            and isinstance(right_metrics[key], (int, float))
            and not isinstance(right_metrics[key], bool)
        }
        left_categories = set(left.get("failure_categories", []))
        right_categories = set(right.get("failure_categories", []))
        left_missed = left.get("missed_relevant_chunk_ids", [])
        right_missed = right.get("missed_relevant_chunk_ids", [])
        comparisons.append({
            "query": query,
            "metric_deltas": metric_deltas,
            "diagnostics_cleared": sorted(left_categories - right_categories),
            "diagnostics_added": sorted(right_categories - left_categories),
            "first_missed_count": len(left_missed) if isinstance(left_missed, list) else None,
            "second_missed_count": len(right_missed) if isinstance(right_missed, list) else None,
        })

    first_metrics = first.get("metrics", {})
    second_metrics = second.get("metrics", {})
    if not isinstance(first_metrics, Mapping):
        first_metrics = {}
    if not isinstance(second_metrics, Mapping):
        second_metrics = {}
    aggregate_deltas = {
        key: second_metrics[key] - first_metrics[key]
        for key in sorted(first_metrics.keys() & second_metrics.keys())
        if isinstance(first_metrics[key], (int, float))
        and not isinstance(first_metrics[key], bool)
        and isinstance(second_metrics[key], (int, float))
        and not isinstance(second_metrics[key], bool)
    }
    return {
        "configuration_changes": config_changes,
        "aggregate_metric_deltas": aggregate_deltas,
        "query_outcomes": comparisons,
        "common_query_count": len(comparisons),
        "interpretation_note": (
            "These are observed associations between changed settings and run outcomes, "
            "not proof that a setting caused the change. Isolate one variable, keep the "
            "benchmark fixed, and repeat runs before drawing a causal conclusion."
        ),
    }
