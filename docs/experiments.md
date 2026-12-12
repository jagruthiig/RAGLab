# Experiment tracking and failure analysis

The benchmark runner now saves one JSON record per retrieval method under reports/experiments/. Each record includes a run ID, UTC timestamp, configuration, aggregate metrics, per-query latency, ranked chunks, and relevant chunks that were not retrieved.

## Run experiments

```powershell
pip install -e ".[dev,embeddings]"
python scripts/run_benchmark.py
```

Each execution creates new JSON files. The reports directory is local output and is ignored by Git, so repeated runs do not clutter commits.

## Inspect a run

The JSON record contains:

- `run_id`, `name`, and `created_at`: identify the run.
- `config`: settings recorded by the runner.
- `metrics`: average retrieval metrics and timing.
- `query_results`: metrics, ranked chunks, and missed relevant chunk IDs for each question.

A missed relevant chunk is a useful debugging signal. Inspect the query, expected evidence, retrieved text, and ranking to decide whether the problem comes from vocabulary mismatch, chunk boundaries, embedding behavior, or ranking.

## Timing caveat

Latency is measured around each call to `retrieve()`. The first call may include one-time model initialization or other warm-up costs, depending on the embedder. These measurements are useful for local comparisons, but they are not a controlled performance benchmark. For fair latency comparisons, warm up each method, repeat queries, and report distributions such as median and p95.

## Current limits

The runner records the configuration supplied by the script; it does not automatically capture every library version or hardware detail. It also does not yet support experiment filtering, charts, statistical significance tests, or a database-backed history.
