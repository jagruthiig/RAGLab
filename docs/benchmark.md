# Benchmark dataset and experiment runner

The benchmark under `data/benchmark/` is a small, fixed development corpus. It contains short Markdown documents and queries with source-level relevance grades and exact evidence-span judgments. The labels are part of the dataset, not generated from any retriever's output. All thirteen current cases are explicitly marked `development`; there is no held-out test set yet. The eight short source documents cover retrieval metrics, BM25, dense vectors, hybrid search, chunking, reranking, grounded generation, and evaluation design.

The runner loads the documents, chunks each file into one chunk for the original baseline, maps relevant source paths to chunk IDs for chunk-level metrics, and also preserves source labels for source-level metrics. It evaluates dense, BM25, hybrid, and hybrid-plus-reranking retrieval using the same cases.

## Run it

Install the development and embedding dependencies:

```powershell
pip install -e ".[dev,embeddings]"
```

Then run from the repository root:

```powershell
python scripts/run_benchmark.py
```

The first run may download the embedding and cross-encoder models if they are not already cached. The runner validates the benchmark metadata and evidence annotations before printing chunk-level Recall@1/3/5, MRR, and nDCG@1/3/5, plus passage-level evidence metrics for each method.

## Reading the results

- Recall@K measures how many judged-relevant chunks were retrieved.
- MRR rewards putting the first relevant chunk near the top.
- nDCG rewards good ordering and uses the relevance grades.

Do not assume hybrid must win. A small benchmark is useful for checking the pipeline and spotting examples to inspect, but it is not enough to claim a general performance advantage. For a meaningful study, grow the corpus and query set, review relevance labels, and repeat runs with the same settings.

## Current scope

The runner now saves local experiment records with configuration, aggregate metrics, per-query latency, ranked chunks, and missed relevant chunk IDs. It is still a lightweight tracker: it does not automatically capture every package version or hardware detail, split datasets, or provide statistical confidence intervals. See docs/experiments.md.


## Chunk-level and source-level labels

The benchmark's ground truth currently identifies relevant source files. The
loader supports two views of those labels:

- Chunk-level: every chunk created from a relevant source is marked relevant.
  This is useful for exact chunk retrieval diagnostics but its denominator
  changes when chunk size or overlap changes.
- Source-level: retrieved chunks are collapsed to unique source paths, with
  each source counted once at its first retrieved position. The denominator
  is stable across chunking configurations.

Ablation records include both metric families. Prefer `source_recall@K`,
`source_mrr`, and `source_ndcg@K` for comparing chunking configurations.
These metrics evaluate whether the right document was found. The passage-level
judgments below add a finer check of whether retrieval reaches the
answer-bearing region.


## Passage-level judgments

Each benchmark case now also contains `relevant_passages`. A passage
annotation has an ID, source path, exact text, and relevance grade. The loader
finds that exact text in the normalized source document and records its
character offsets. Missing or repeated passage text is rejected so the
annotation cannot silently point at the wrong location.

Ablation runs include passage-level Recall@K, MRR, and nDCG in addition to
chunk- and source-level metrics. A retrieved chunk counts for a passage when
its character range overlaps the judged evidence span. This tests whether
retrieval reaches the answer-bearing region, but does not prove semantic
entailment or that the full passage is present in the chunk.


## Dataset metadata and validation

Each query case has a stable `id`, a `split`, a rough `difficulty` label,
and a `query_type` label. Current query types are lexical, semantic,
conceptual, multi-source, and ambiguous. Difficulty is a human-assigned
working label, not a measured property of the query.

Validate the dataset independently:

```powershell
python scripts/validate_benchmark.py
```

The validator checks unique case IDs, required metadata, valid source
references, non-negative relevance grades, and exact passage text that occurs
once in its declared source. It reports counts for train, development, and
test splits, as well as repeated query text.

All existing cases are currently development data. This is intentional:
thirteen questions over eight short documents are still not enough to make credible train/development/test partitions. Do not call the current score a held-out test result. Grow the
corpus and annotation set before creating a genuinely untouched test split.

The benchmark loaders accept an optional `split="train"`,
`split="development"`, or `split="test"` argument. Omitting it loads all
cases for backward compatibility. A requested split with no cases raises
a clear error rather than silently evaluating an empty set.


## Current topic coverage

The current development set includes exact-term and paraphrased questions about
BM25, dense retrieval, hybrid rank fusion, retrieval metrics, chunk overlap,
structure-aware chunking, reranker candidate limits, reranking cost, citation
support, abstention, held-out evaluation, and near-duplicate query leakage.
These examples broaden the smoke test, but they are still authored from a
small synthetic corpus and are not representative of production traffic.


## Answerability benchmark

Questions whose answers are absent from the corpus are tracked separately in
`data/benchmark/answerability_cases.json`. This avoids forcing an
unanswerable question into the retrieval relevance schema, which requires at
least one relevant source and passage.

The separate development set currently has three answerable and three
unanswerable questions. Run `python scripts/validate_benchmark.py` to check
both benchmark datasets and print their counts. The answerability set is
intended to exercise the pipeline's abstention behavior; it is too small to
support claims about real-world false-answer rates.


## Reliability audit

The structural validator is complemented by a non-blocking reliability audit in
`raglab.evaluation_audit.audit_benchmark_reliability`. It flags normalized
duplicate questions, equivalent questions assigned to different splits,
reused evidence text across cases, and mismatches between positive source and
passage labels. These are review warnings, not automatic proof that an
annotation is wrong. The audit is included in `python scripts/validate_benchmark.py`.

The same module exposes `audit_metric_record` for checking metric payloads.
It preserves missing values as missing, flags non-finite or non-numeric values,
checks bounded metrics for values outside [0, 1], and flags negative latency,
cost, or token counts. It does not silently replace missing measurements with
zero. Neither audit can determine semantic relevance or faithfulness; human
review remains necessary.


## Human annotation workflow

Create an independent annotation round without overwriting the benchmark:

```powershell
python scripts/annotation_workflow.py template --output data/annotations/round-1.json
```

The generated file contains one task per benchmark question, source candidates,
and empty source/passage judgment lists. Annotators should independently fill
`annotations` records using this shape:

```json
{
  "case_id": "recall-at-k",
  "annotator_id": "reviewer-01",
  "source_judgments": [{"source": "retrieval-metrics.md", "grade": 3}],
  "passage_judgments": [{
    "passage_id": "recall-evidence-1",
    "source": "retrieval-metrics.md",
    "text": "Exact passage copied from the source document.",
    "grade": 3
  }],
  "comments": "Optional rationale or ambiguity note."
}
```

Grades are ordinal working labels from 0 (not relevant) to 3 (highly relevant).
Passage text must occur exactly once in its declared source. Each annotator may
submit one record per case; use distinct annotator IDs for independent reviews.
Validate a completed round with:

```powershell
python scripts/annotation_workflow.py validate data/annotations/round-1.json
```

The report computes exact agreement and nominal Cohen's kappa for overlapping
source and passage labels. Kappa is intentionally reported as nominal despite
the ordinal grades, so it should be treated as a simple baseline rather than a
weighted agreement statistic. Agreement does not prove correctness. Resolve
disagreements through adjudication, preserve the original individual labels,
and only then create a separately versioned adjudicated benchmark. Keep any
held-out test labels inaccessible during development and tuning.
