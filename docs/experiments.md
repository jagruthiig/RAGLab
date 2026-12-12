# Experiment tracking and failure analysis

The benchmark runner now saves one JSON record per retrieval method under reports/experiments/. Each record includes a run ID, UTC timestamp, configuration, aggregate metrics, per-query latency, ranked chunks, and relevant chunks that were not retrieved.

## Run experiments

```powershell
pip install -e ".[dev,embeddings]"
python scripts/run_benchmark.py
```

Each execution creates new JSON files. The reports directory is local output and is ignored by Git, so repeated runs do not clutter commits.

## Inspect a run

The API and dashboard can now retrieve an individual run and compare two run IDs. Comparisons show aggregate metric deltas and aligned per-query differences, including latency and missed relevant chunks. A positive Recall/nDCG/MRR delta indicates a higher score; a negative latency delta indicates a faster second run.

The JSON record contains:

- `run_id`, `name`, and `created_at`: identify the run.
- `config`: settings recorded by the runner.
- `metrics`: average retrieval metrics and timing.
- `query_results`: metrics, ranked chunks, and missed relevant chunk IDs for each question.

A missed relevant chunk is a useful debugging signal. Inspect the query, expected evidence, retrieved text, and ranking to decide whether the problem comes from vocabulary mismatch, chunk boundaries, embedding behavior, or ranking.

## Timing caveat

Latency is measured around each call to `retrieve()`. The first call may include one-time model initialization or other warm-up costs, depending on the embedder. These measurements are useful for local comparisons, but they are not a controlled performance benchmark. For fair latency comparisons, warm up each method, repeat queries, and report distributions such as median and p95.

## Current limits

The runner records the configuration supplied by the script; it does not automatically capture every library version or hardware detail. It still does not provide statistical significance tests, repeated-run distributions, experiment filtering, or database-backed history. The dashboard chart is a descriptive view of two runs, not a statistical conclusion.


## Controlled ablation studies

The `raglab.optimization.run_chunking_ablation` function and
`POST /experiments/ablation` endpoint create a bounded matrix of configurations.
They can vary chunk size and overlap, hybrid RRF constants, and reranker
candidate-pool sizes. Each configuration is stored using the same experiment
record format, which means the existing inspection and comparison features
work without a second results format.

Keep one variable fixed while changing another when you want to isolate its
effect. A full Cartesian matrix is useful for exploration but can make it
harder to attribute a result to one parameter. The API caps a matrix at 40
configurations.

### Important benchmark caveat

The current benchmark relevance annotations identify source files. The loader
maps every chunk from a relevant source to a relevant chunk ID. If a source is
split into multiple chunks, this treats all of those chunks as relevant, even
when only one passage may answer the query. This can bias Recall and nDCG
against smaller chunks and makes chunking ablations preliminary. The next
evaluation improvement should add passage-level relevance labels or a
source-level metric that counts a source as retrieved when any of its chunks
appears in the ranking.


## Source-level metrics in ablation runs

Ablation runs now save both chunk-level and source-level metric families.
Source-level metrics collapse the ranked chunk list to unique source paths
before calculating Recall@K, MRR, and nDCG. This prevents a source split into
many chunks from receiving extra weight in the source-level denominator.

For chunk-size and overlap comparisons, inspect `source_recall@K`,
`source_ndcg@K`, and `source_mrr` alongside latency. The original
chunk-level metrics remain available, but their relevance denominator changes
with chunking. Source-level evaluation still cannot tell whether the exact
answer-bearing passage was found; that requires passage-level judgments.


## Passage-level metrics

Ablation records also include `passage_recall@K`, `passage_mrr`, and
`passage_ndcg@K`. These measure whether ranked chunks overlap the explicitly
annotated evidence spans. They complement source-level metrics: source metrics
show whether retrieval found the right document, while passage metrics check
whether it reached the answer-bearing region. Neither metric family proves
that a generated answer is entailed by the retrieved text.
