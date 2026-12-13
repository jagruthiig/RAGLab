"""Paired bootstrap comparisons for repeated retrieval experiments."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def compare_repeated_groups(
    records: Sequence[Mapping[str, Any]],
    first_group_id: str,
    second_group_id: str,
    metric: str,
    *,
    bootstrap_samples: int = 5000,
    seed: int = 42,
) -> dict[str, object]:
    """Compare two repeated-run groups using paired query-level bootstrap.

    Repetitions are averaged within each query first. Bootstrap resampling then
    samples paired queries, preserving the pairing between the two systems.
    The p-value is a two-sided centered-bootstrap approximation, not an exact
    randomization test.
    """
    if not first_group_id or not second_group_id or first_group_id == second_group_id:
        raise ValueError("choose two different non-empty run-group IDs")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty string")
    if (
        not isinstance(bootstrap_samples, int)
        or isinstance(bootstrap_samples, bool)
        or not 100 <= bootstrap_samples <= 50000
    ):
        raise ValueError("bootstrap_samples must be between 100 and 50000")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    groups: dict[str, list[Mapping[str, Any]]] = {
        first_group_id: [],
        second_group_id: [],
    }
    for record in records:
        if not isinstance(record, Mapping):
            continue
        metadata = record.get("metadata", {})
        if isinstance(metadata, Mapping):
            group_id = metadata.get("run_group_id")
            if isinstance(group_id, str) and group_id in groups:
                groups[group_id].append(record)

    if not groups[first_group_id] or not groups[second_group_id]:
        raise ValueError("both run groups must contain saved repetitions")
    if len(groups[first_group_id]) < 2 or len(groups[second_group_id]) < 2:
        raise ValueError("each group must contain at least two measured repetitions")

    def query_values(group_records: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
        values: dict[str, list[float]] = defaultdict(list)
        expected_queries: set[str] | None = None
        expected_config: Mapping[str, Any] | None = None
        for record in group_records:
            config = record.get("config", {})
            if not isinstance(config, Mapping):
                raise ValueError("saved run config must be an object")
            if expected_config is None:
                expected_config = config
            elif config != expected_config:
                raise ValueError("all repetitions in a group must use the same configuration")
            rows = record.get("query_results", [])
            if not isinstance(rows, list):
                raise ValueError("saved query_results must be a list")
            seen: set[str] = set()
            for row in rows:
                if not isinstance(row, Mapping) or not isinstance(row.get("query"), str):
                    raise ValueError("saved query result is malformed")
                query = row["query"]
                if query in seen:
                    raise ValueError("a run contains duplicate query labels")
                seen.add(query)
                metrics = row.get("metrics", {})
                value = metrics.get(metric) if isinstance(metrics, Mapping) else None
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"metric {metric!r} is missing or invalid for query {query!r}")
                values[query].append(float(value))
            query_set = set(seen)
            if expected_queries is None:
                expected_queries = query_set
            elif query_set != expected_queries:
                raise ValueError("repetitions must contain the same benchmark questions")
        return {query: values[query] for query in values}

    first = query_values(groups[first_group_id])
    second = query_values(groups[second_group_id])
    if first.keys() != second.keys():
        raise ValueError("run groups must contain the same benchmark questions")
    common = sorted(first.keys() & second.keys())
    if len(common) < 2:
        raise ValueError("at least two common benchmark queries are required")

    differences = [
        fmean(second[query]) - fmean(first[query])
        for query in common
    ]
    observed = fmean(differences)
    rng = random.Random(seed)
    bootstrap_means: list[float] = []
    null_means: list[float] = []
    centered = [value - observed for value in differences]
    count = len(differences)
    for _ in range(bootstrap_samples):
        indices = [rng.randrange(count) for _ in range(count)]
        bootstrap_means.append(fmean(differences[index] for index in indices))
        null_means.append(fmean(centered[index] for index in indices))

    lower = _percentile(bootstrap_means, 0.025)
    upper = _percentile(bootstrap_means, 0.975)
    extreme = sum(abs(value) >= abs(observed) for value in null_means)
    p_value = (extreme + 1) / (bootstrap_samples + 1)

    return {
        "metric": metric,
        "first_group_id": first_group_id,
        "second_group_id": second_group_id,
        "first_repetitions": len(groups[first_group_id]),
        "second_repetitions": len(groups[second_group_id]),
        "paired_query_count": count,
        "first_mean": fmean(fmean(first[query]) for query in common),
        "second_mean": fmean(fmean(second[query]) for query in common),
        "mean_paired_difference": observed,
        "confidence_interval_95": {"lower": lower, "upper": upper},
        "bootstrap_p_value": p_value,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "interpretation": (
            "Positive differences favor the second group for higher-is-better "
            "metrics; negative differences favor the first. The interval and "
            "p-value resample paired benchmark questions after averaging "
            "repetitions within each question. Queries, not repetitions, are "
            "the independent resampling units. With a small benchmark, these "
            "estimates are exploratory and should not be treated as strong "
            "evidence of general performance."
        ),
    }
