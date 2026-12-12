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
