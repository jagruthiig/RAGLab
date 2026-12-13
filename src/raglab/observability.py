"""Small JSON-backed store and summaries for RAG pipeline traces."""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Mapping
from uuid import uuid4


def save_trace(record: Mapping[str, object], directory: str | Path) -> Path:
    """Persist one trace as an atomic JSON file keyed by its trace ID."""
    trace_id = record.get("trace_id")
    if not isinstance(trace_id, str) or len(trace_id) != 32 or any(
        char not in "0123456789abcdef" for char in trace_id
    ):
        raise ValueError("trace_id must be a 32-character lowercase hexadecimal string")
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{trace_id}.json"
    temporary = target.with_name(f".{trace_id}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(record), ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_trace_history(directory: str | Path, *, limit: int = 100) -> list[dict[str, object]]:
    """Load newest valid trace records, skipping malformed files."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    root = Path(directory)
    if not root.exists():
        return []
    records: list[dict[str, object]] = []
    for path in sorted(root.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("trace_id"), str):
            records.append(value)
            if len(records) >= limit:
                break
    return records


def summarize_trace_history(records: list[Mapping[str, object]]) -> dict[str, object]:
    """Summarize latency distributions and observed failed executions by stage."""
    stage_values: dict[str, list[float]] = defaultdict(list)
    stage_failures: dict[str, int] = defaultdict(int)
    totals: list[float] = []
    failed_traces = 0
    for record in records:
        if record.get("status") == "error":
            failed_traces += 1
        total = record.get("latency_ms")
        if isinstance(total, (int, float)) and not isinstance(total, bool) and math.isfinite(total) and total >= 0:
            totals.append(float(total))
        stages = record.get("stages", [])
        if not isinstance(stages, list):
            continue
        for stage in stages:
            if not isinstance(stage, dict) or not isinstance(stage.get("name"), str):
                continue
            name = stage["name"]
            if stage.get("status") == "error":
                stage_failures[name] += 1
            duration = stage.get("duration_ms")
            if isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration) and duration >= 0:
                stage_values[name].append(float(duration))
    distributions = {
        name: {
            "count": len(values),
            "mean_ms": mean(values),
            "median_ms": median(values),
            "max_ms": max(values),
            "failure_count": stage_failures.get(name, 0),
        }
        for name, values in sorted(stage_values.items())
    }
    for name, failures in stage_failures.items():
        if name not in distributions:
            distributions[name] = {"count": 0, "mean_ms": 0.0, "median_ms": 0.0,
                                   "max_ms": 0.0, "failure_count": failures}
    return {
        "trace_count": len(records),
        "failed_trace_count": failed_traces,
        "mean_latency_ms": mean(totals) if totals else 0.0,
        "stages": distributions,
    }


def utc_timestamp() -> str:
    """Return an offset-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()
