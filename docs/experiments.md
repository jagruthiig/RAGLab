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
when only one passage may answer the query. This can bias chunk-level Recall
and nDCG against smaller chunks. Use source-level and passage-level metrics
for chunking comparisons, while treating the small hand-labelled benchmark
as a development dataset rather than broad evidence of retrieval quality.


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

Ablation records include `passage_recall@K`, `passage_mrr`, and
`passage_ndcg@K` to measure whether ranked chunks overlap explicitly judged
evidence spans. They now also include `passage_coverage@K`, the average
fraction of each relevant passage covered by the union of top-K chunk spans,
and `passage_complete_recall@K`, the fraction of relevant passages fully
covered. Overlapping chunks are merged before coverage is counted, so repeated
characters are not double-counted. These measures complement source-level
metrics, but they are character-span checks rather than semantic entailment
tests and do not prove that a generated answer is supported.


## Retrieval failure diagnosis

Every benchmark and ablation run now stores deterministic per-query diagnostic
categories alongside the ranked chunks:

- `relevant_source_not_retrieved`: none of the retrieved chunks came from a judged relevant source.
- `right_source_wrong_passage`: a relevant source appeared, but no retrieved chunk overlapped a judged evidence span.
- `relevant_passage_ranked_low`: evidence was retrieved, but its first overlapping chunk was below rank one.
- `evidence_retrieved_at_rank_1`: a chunk overlapping judged evidence appeared first.
- `repeated_source_dominance`: at least two results beyond the first per-source occurrence came from already-seen sources.
- `exact_duplicate_chunk_content`: at least two retrieved chunks have identical normalized text.

Each query record includes short notes explaining the observed category.
Aggregate records include a rate for each category observed in that run.
The Streamlit experiment inspector displays these categories and notes.

These are diagnostic heuristics based on the benchmark labels and returned
ranking. They identify observable failure patterns; they do not prove the
underlying cause. For example, a wrong-passage result may come from chunk
boundaries, lexical mismatch, embedding behavior, or ranking. Inspect the
retrieved text and configuration before deciding what to change.


## Cross-run retrieval error attribution

The experiment comparison endpoint now adds an attribution summary for the
same questions appearing in both runs. It lists configuration fields that
changed, aggregate metric deltas, and per-question changes in retrieval
metrics, missed relevant chunk counts, and diagnostic categories that cleared
or appeared. The dashboard displays this next to the existing run comparison.

Use it to form a debugging hypothesis. For example, if changing chunk size is
the only configuration difference and several questions gain passage coverage,
that is evidence worth investigating. It is not proof that chunk size caused
the improvement: model warm-up, nondeterminism, small benchmark size, and
interacting settings can affect results. Keep the benchmark fixed, change one
variable at a time, and repeat runs before making a causal claim. Chunk IDs can
change when chunking changes, so attribution compares missed-item counts and
diagnostic patterns rather than treating IDs from different chunk layouts as
directly comparable.


## Retrieval configuration recommendations

`POST /experiments/recommend` reads saved experiment records and
ranks eligible configurations using a selected quality metric and mean retrieval
latency. It reports the highest-quality run, the fastest run, and the Pareto
frontier. The dashboard exposes passage coverage, complete passage recall,
source recall, Recall, and nDCG as quality objectives, with an optional
latency ceiling.

Quality and latency are kept separate rather than combined with arbitrary
weights. A run is Pareto-dominated when another run is at least as good on both
quality and latency and strictly better on one. The frontier contains the
remaining trade-offs.

Only records containing the selected metric and mean latency are eligible.
Compare runs made on the same benchmark and compatible settings. If strategies
or models differ, use the result as a broad shortlist, then run controlled
comparisons. This is a decision aid, not an automatic production optimizer.


## Repeated runs and runtime metadata

Use `run_repeated_experiment` or `POST /experiments/repeat` to evaluate one
configuration more than once. The runner performs the requested warm-up passes
without saving them, then writes each measured repetition as a normal JSON
experiment record. Records share a `metadata.run_group_id` and include their
repetition index, requested seed, warm-up count, and a small runtime snapshot
(Python implementation/version, platform, and selected installed package
versions).

The response summarizes every metric shared by all repetitions with mean,
population standard deviation, median, and nearest-rank p95. Query latency is
also summarized across all measured query calls. With very few repetitions,
p95 is coarse; use more repetitions for a meaningful tail-latency estimate.

The seed is recorded for traceability but is not applied globally. BM25 and
the current exact vector search are deterministic for fixed inputs, while
external model runtimes, hardware, and future stochastic components may vary.
A recorded environment snapshot improves reproducibility but does not guarantee
bit-for-bit identical results. Compare repeated runs on the same machine,
benchmark, and configuration before comparing environments.


## Statistical comparison of repeated runs

When two retrieval configurations have repeated-run groups, use
`compare_repeated_groups` or `POST /experiments/statistical-compare`.
The comparison first averages each query's metric across repetitions, then
resamples paired queries with replacement. This preserves the fact that both
retrievers answered the same benchmark questions.

The response includes the mean paired difference (second group minus first),
a percentile 95% bootstrap confidence interval, and a two-sided centered
bootstrap p-value. Positive differences favor the second group for
higher-is-better metrics such as Recall, nDCG, and MRR. Each group must contain
at least two repetitions, use one consistent configuration internally, and
contain the same benchmark questions. At least two common questions are
required.

The bootstrap resampling unit is the benchmark question, not an individual
repetition. Repetitions are averaged within each question before resampling.
This avoids treating repeated measurements of the same question as independent
questions. The p-value is a centered-bootstrap approximation, not an exact
randomization test. A small fixed benchmark produces wide uncertainty and
limited generalization; interpret these results as exploratory, not as proof
that one retriever is universally better. The bootstrap seed controls the
resampling calculation, not model execution.
