# Retrieval evaluation

Retrieval quality needs to be measured against queries with known relevant chunks. An evaluation case stores a query and a mapping from relevant chunk IDs to relevance grades.

## Metrics

### Recall@K

The fraction of known relevant chunks found in the first K results:

```
Recall@K = relevant chunks in top K / all relevant chunks
```

A high recall means the retriever is finding the evidence, even if it does not rank every chunk first.

### Mean Reciprocal Rank (MRR)

For each query, take the reciprocal of the rank of its first relevant result. If the first relevant result is second, its reciprocal rank is 1/2. If no relevant result is retrieved, it is zero. MRR is the mean across queries.

### nDCG@K

Normalized discounted cumulative gain evaluates ordering and supports graded relevance. More relevant chunks receive higher gains, and results lower in the ranking receive a logarithmic discount. The score is normalized against the ideal ordering and ranges from 0 to 1.

## Usage

```python
from raglab.evaluation import EvaluationCase, evaluate_retriever

cases = [
    EvaluationCase(
        query="How does attention work?",
        relevance={"chunk-12": 3, "chunk-18": 1},
    ),
]

metrics = evaluate_retriever(retriever, cases, ks=(1, 3, 5))
print(metrics)
```

Every retrieval method must be evaluated with the same queries, chunk corpus, relevance labels, and K values for a fair comparison. Create relevance labels before comparing systems; do not label results based on what one retriever happened to return.

## Current limits

The evaluator reports mean metrics over the supplied cases. It does not create ground-truth labels, split datasets, persist experiment runs, or assess generated answers. Those are separate tasks. The quality of the numbers depends on the quality and coverage of the relevance judgments.


## Source-level evaluation

Chunk-level metrics treat each judged chunk as a separate relevant item. That
is useful when relevance labels identify exact passages, but it can distort
comparisons when labels only identify a source document and different
chunking configurations create different numbers of chunks.

RAGLab now also supports source-level evaluation. It collapses the retrieved
ranking to unique source paths, keeping each source at the position of its
first retrieved chunk. It then calculates:

- `source_recall@K`: fraction of relevant sources found in the first K unique sources.
- `source_mrr`: reciprocal rank of the first relevant source.
- `source_ndcg@K`: graded ranking quality over unique sources.

Use `evaluate_retriever_by_source` with `SourceEvaluationCase` objects. It accepts an optional `candidate_k`; ablation runs pass the full chunk count so source ranks are built from the full available corpus rather than a truncated top-K chunk list.
Source-level metrics are more appropriate for the current source-labelled
benchmark when comparing chunking configurations. They do not prove that the
retrieved passage within a source contains the answer; passage-level labels
are still needed for that.
