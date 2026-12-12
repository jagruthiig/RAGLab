# Benchmark dataset and experiment runner

The benchmark under data/benchmark/ is a small, fixed example corpus. It contains short Markdown documents and queries with relevance grades assigned to source files. The labels are part of the dataset, not generated from any retriever's output.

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

The first run may download the embedding and cross-encoder models if they are not already cached. The runner prints chunk-level Recall@1/3/5, MRR, and nDCG@1/3/5, plus passage-level evidence metrics for each method.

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
