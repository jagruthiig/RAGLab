# Answer evaluation

RAGLab now has three different kinds of answer checks. They answer different questions, so keep their results separate.

## 1. Citation structure

`validate_citations` checks whether labels such as [S1] exist in the evidence supplied to the generator. `evaluate_answer` reports citation precision and sentence-level citation coverage. These are formatting/traceability checks, not proof that a claim is correct.

## 2. Reference-answer relevance baseline

The answer benchmark stores a question and a human-written reference answer:

```json
{
  "question": "What does BM25 use?",
  "reference_answer": "BM25 uses term frequency and inverse document frequency."
}
```

Load the dataset and compare a generated answer:

```python
from raglab.answer_evaluation import answer_relevance, load_answer_cases

cases = load_answer_cases("data/benchmark/answer_cases.json")
score = answer_relevance(response.answer, cases[0].reference_answer)
print(score.precision, score.recall, score.f1)
```

This is token-overlap F1, included as a simple reproducible baseline. It can penalise valid paraphrases and reward answers that repeat words without being correct. It is not a semantic answer-relevance judge.

## 3. Claim-level grounding review

A claim assessment records whether a claim is supported and which retrieved chunk IDs support it:

```python
from raglab.answer_evaluation import ClaimAssessment, evaluate_claim_support

review = evaluate_claim_support(
    response,
    [
        ClaimAssessment(
            claim="BM25 uses term frequency.",
            is_supported=True,
            evidence_chunk_ids=("chunk-id-from-response",),
        ),
        ClaimAssessment(
            claim="BM25 uses neural embeddings.",
            is_supported=False,
        ),
    ],
)
print(review.faithfulness)
print(review.unsupported_claims)
```

The current function aggregates supplied assessments and checks that evidence IDs belong to the response. It does not independently determine whether a claim is entailed by a passage. Assessments should come from human review until a model-based judge has been validated against human labels.

## Comparing configurations fairly

Use the same question set and reference answers for every configuration. Keep model names, prompt version, retrieval settings and generation settings with each run. Compare per-question results as well as averages; a single mean can hide queries where a configuration fails.

## Limits and next steps

The current benchmark uses a small set of hand-written examples. Token F1 is a lexical baseline, and claim support is human-labelled. There is no automatic semantic faithfulness judge yet. A credible judge needs a labelled validation set, agreement analysis against human reviewers, and explicit treatment of uncertain or conflicting evidence.


## Compare answer configurations

If each configuration is run on the same ordered question set, compare their mean answer and citation metrics:

```python
from raglab.answer_evaluation import compare_answer_runs, load_answer_cases

cases = load_answer_cases("data/benchmark/answer_cases.json")
results = compare_answer_runs(
    {
        "hybrid": hybrid_responses,
        "hybrid_reranked": reranked_responses,
    },
    cases,
)
print(results)
```

Each response must correspond to the matching question at the same position. The function rejects mismatched question order rather than comparing unrelated outputs. Use the same dataset, prompt, model settings and evaluation procedure when comparing runs.
