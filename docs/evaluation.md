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
Source-level metrics are useful for document discovery and comparing
chunking configurations. They do not prove that the retrieved passage within
a source contains the answer; use the passage-level metrics below for that
finer retrieval check.


## Passage-level evaluation

Source labels are still too broad for a question such as "did retrieval find
the sentence that answers this?" RAGLab's benchmark now also supports
`PassageEvaluationCase` and `PassageJudgment`. Each judgment records a
passage ID, source path, character offsets, and relevance grade.

The benchmark JSON keeps the exact passage text readable. The loader resolves
that text to offsets in the normalized source document and rejects missing or
ambiguous text. During evaluation, a retrieved chunk is credited with a
passage when its source matches and its character range overlaps that passage.
Each passage is counted only once, at the first retrieved chunk that overlaps
it.

The resulting metrics are `passage_recall@K`, `passage_mrr`, and
`passage_ndcg@K`. Ablation runs save these alongside chunk- and source-level
metrics. The overlap rule means this is evidence-span retrieval, not a
sentence-entailment test: it does not establish that the chunk fully contains
the passage or that a generated answer is supported by it.


## Evidence coverage

Passage overlap is a useful first check, but a one-character overlap should
not be treated as complete evidence retrieval. The passage evaluator therefore
also reports two coverage metrics:

- `passage_coverage@K`: average fraction of each positive-grade judged
  passage covered by the union of the top-K retrieved chunk character spans.
- `passage_complete_recall@K`: fraction of positive-grade passages fully
  covered by the top-K retrieved chunks.

Coverage is calculated per source and uses character offsets in the normalized
document. Intersections are clipped to the judged passage, sorted, and merged
before counting, so overlapping chunks cannot count the same character twice.
Different chunks may jointly cover a passage.

These are geometric span-coverage measures, not semantic entailment checks.
A chunk can cover the annotated characters without actually supporting a
particular generated claim. The benchmark annotations also remain small and
hand-labelled, so interpret aggregate results accordingly.
