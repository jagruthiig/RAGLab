# Benchmark dataset and experiment runner

The benchmark under data/benchmark/ is a small, fixed example corpus. It contains short Markdown documents and queries with relevance grades assigned to source files. The labels are part of the dataset, not generated from any retriever's output.

The runner loads the documents, chunks each file into one chunk (the benchmark files are deliberately short), maps relevant source paths to chunk IDs, and evaluates dense, BM25, hybrid, and hybrid-plus-reranking retrieval using the same cases.

## Run it

Install the development and embedding dependencies:

```powershell
pip install -e ".[dev,embeddings]"
```

Then run from the repository root:

```powershell
python scripts/run_benchmark.py
```

The first run may download the embedding and cross-encoder models if they are not already cached. The runner prints Recall@1/3/5, MRR, and nDCG@1/3/5 for each method.

## Reading the results

- Recall@K measures how many judged-relevant chunks were retrieved.
- MRR rewards putting the first relevant chunk near the top.
- nDCG rewards good ordering and uses the relevance grades.

Do not assume hybrid must win. A small benchmark is useful for checking the pipeline and spotting examples to inspect, but it is not enough to claim a general performance advantage. For a meaningful study, grow the corpus and query set, review relevance labels, and repeat runs with the same settings.

## Current scope

The runner now saves local experiment records with configuration, aggregate metrics, per-query latency, ranked chunks, and missed relevant chunk IDs. It is still a lightweight tracker: it does not automatically capture every package version or hardware detail, split datasets, or provide statistical confidence intervals. See docs/experiments.md.
