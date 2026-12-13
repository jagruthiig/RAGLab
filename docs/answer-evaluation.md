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


## Answerability and abstention

Retrieval relevance and answerability are separate labels. A query can be
unanswerable even when a retriever returns several plausible-looking chunks.
The answerability dataset therefore lives separately at
`data/benchmark/answerability_cases.json` and labels whether the current
document corpus contains enough evidence to answer each question.

When a generator cannot answer from the supplied evidence, the prompt asks it
to begin with the exact marker `[ABSTAIN]`. The RAG pipeline removes that
marker from the user-facing answer and sets `RAGResponse.abstained=True`.
The existing no-results path also abstains before calling the generator.
This is an explicit model/pipeline decision, not a semantic proof that the
corpus truly lacks an answer.

Evaluate predictions against the answerability labels:

```python
from raglab.answer_evaluation import (
    evaluate_abstention,
    load_answerability_cases,
)

cases = load_answerability_cases(
    "data/benchmark/answerability_cases.json",
    split="development",
)
result = evaluate_abstention(responses, cases)
print(result.false_answer_rate)
print(result.false_abstention_rate)
print(result.abstention_f1)
```

Unanswerable questions are the positive class. A false answer occurs when a
question is labelled unanswerable but the pipeline does not abstain. A false
abstention occurs when the corpus can answer the question but the pipeline
abstains anyway. Abstention precision, recall and F1 summarize this decision;
false-answer and false-abstention rates expose the two error types separately.

The current dataset contains only six hand-written development questions
(three answerable and three unanswerable). It is a functional test set, not a
reliable estimate of production answerability performance. The marker also
depends on the generator following the prompt; it is not a calibrated
confidence score.


## End-to-end RAG run evaluation

Use `evaluate_rag_run` to combine response-level checks for a batch of
questions. It reports mean citation coverage, citation precision, the
proportion of responses with valid referenced citation labels, mean and p95
pipeline latency, and reference-answer token F1 when reference cases are
provided. If answerability labels are supplied, it also reports abstention
accuracy, precision, recall, F1, false-answer rate, and false-abstention rate.

```python
from raglab.answer_evaluation import (
    evaluate_rag_run,
    load_answer_cases,
    load_answerability_cases,
)

answerability = load_answerability_cases(
    "data/benchmark/answerability_cases.json",
    split="development",
)
references = load_answer_cases("data/benchmark/answer_cases.json")

result = evaluate_rag_run(
    responses,
    answerability_cases=answerability,
    reference_cases=references,
)
print(result.metrics)
for query in result.per_query:
    print(query)
```

The responses must be in the same order as the answerability cases. Reference
answers are matched by exact question text. Abstained responses are excluded
from answer relevance F1 because they did not provide an answer to compare.

The pipeline records elapsed time around retrieval, evidence preparation, and
generation. This is pipeline latency, not the full HTTP round-trip time. The
API returns it as `latency_ms`, and the Ask tab displays it.

These metrics are deliberately not collapsed into one score. Citation
coverage measures whether sentences have citations, not whether the citations
entail the claims. Token F1 is a lexical baseline, not semantic correctness.
Faithfulness still requires reviewed claim assessments through
`evaluate_claim_support` (or a separately validated judge). Latency depends
on hardware, model loading, network conditions, and provider response time.


## Claim-level semantic faithfulness

Citation validation checks whether a label exists; it does not check whether
the cited passage supports the sentence. The separate
`raglab.faithfulness` module evaluates sentence-sized claim candidates
against evidence passages and returns one of three verdicts:

- `supported`: the evidence entails the claim.
- `contradicted`: the evidence conflicts with the claim.
- `insufficient`: the evidence does not establish the claim either way.

```python
from raglab.faithfulness import (
    OpenAIClaimJudge,
    evaluate_response_faithfulness,
)

judge = OpenAIClaimJudge(model="gpt-4o-mini")
evaluation = evaluate_response_faithfulness(response, judge)

print(evaluation.faithfulness)
for judgment in evaluation.judgments:
    print(judgment.verdict, judgment.claim, judgment.explanation)
```

The evaluator uses cited passages when a sentence has recognised citation
labels. If a sentence has no recognised inline citation, it checks against
all passages supplied to the response. Claim extraction is sentence-based,
so a sentence containing multiple factual clauses may need to be split by a
reviewer before evaluation.

### Validate an automated judge against human labels

`data/benchmark/claim_judgments.json` contains a small set of manually
labelled claim/evidence pairs. Load it and measure judge agreement:

```python
from raglab.faithfulness import load_human_claim_cases, validate_judge

cases = load_human_claim_cases("data/benchmark/claim_judgments.json")
validation = validate_judge(cases, judge)

print(validation.accuracy)
print(validation.macro_f1)
print(validation.cohen_kappa)
print(validation.confusion)
print(validation.disagreements)
```

Accuracy and macro-F1 summarise classification performance; Cohen's kappa
adjusts observed agreement for agreement expected from the label frequencies.
Inspect disagreements rather than relying on one aggregate number. The checked-in
examples are a small development set, not enough to establish judge reliability.
Human labels can also be subjective, so use multiple reviewers and adjudicate
disagreements before treating a larger set as a reference standard.

The OpenAI adapter is optional and requires the `generation` extra and an API
key. It sends the claim and evidence to the model with outside knowledge
explicitly disallowed. Model verdicts are still fallible: test the selected
model, prompt, and settings against a larger human-labelled set before using
scores for comparisons or release decisions. A judge should never be treated
as ground truth merely because it returns structured JSON.


## 4. Evaluate a saved query trace

The API persists the generated answer and its citation records with each new
successful trace. A reviewer can attach a reference answer and/or claim-level
support assessments:

```http
POST /traces/{trace_id}/evaluate
Content-Type: application/json
```

Example body:

```json
{
  "reference_answer": "BM25 uses term frequency and inverse document frequency.",
  "claim_assessments": [
    {
      "claim": "BM25 uses term frequency.",
      "is_supported": true,
      "evidence_chunk_ids": ["chunk-id-from-the-trace"]
    }
  ]
}
```

The response includes citation validity, citation coverage, citation
precision, optional reference-answer token-overlap precision/recall/F1,
optional claim-level grounding, and estimated cost. When reviewed claims are
available, it also reports estimated cost per supported claim.

The reviewer supplies the support labels. RAGLab verifies that the referenced
chunk IDs belong to the trace, but it does not decide whether a claim is
entailed by a passage. Token overlap is not semantic correctness. The trace
trade-off summary also aggregates reviewed answer relevance F1, reviewed
claim faithfulness, and estimated cost per supported claim by configuration.
These group summaries are useful only when the compared configurations have
been evaluated on the same question set and document corpus. Older traces
created before answer text and citation content were persisted cannot be
evaluated by this endpoint.

Because traces now retain generated answers and cited passage text, keep the
local trace directory private and avoid using sensitive documents in this
prototype.
