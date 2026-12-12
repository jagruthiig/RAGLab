# Citation checks and answer evaluation

RAGLab can now check whether citation labels in a generated answer refer to chunks that were actually supplied to the model.

## Validate citation labels

```python
from raglab.answer_evaluation import validate_citations

check = validate_citations(response.answer, response.citations)

print(check.is_valid)
print(check.valid_labels)
print(check.invalid_labels)
```

For example, if the pipeline supplied S1 and S2 but the model writes [S4], the validator reports S4 as an invalid label. It does not silently map the invented label to a source.

## Basic answer metrics

```python
from raglab.answer_evaluation import evaluate_answer

metrics = evaluate_answer(response)
print(metrics.citation_coverage)
print(metrics.citation_precision)
```

- **Citation precision**: fraction of distinct citation labels in the answer that exist in the supplied evidence.
- **Citation coverage**: fraction of answer sentences containing at least one recognised citation label.

These are structural checks, not semantic quality scores. A valid [S1] label only proves that S1 was supplied to the model. It does not prove that S1 supports the sentence next to it. Likewise, a sentence can be correctly supported even if the model forgot to cite it.

## What this does not measure

This version does not calculate faithfulness, entailment, factual correctness, or answer relevance. Those require checking the meaning of answer claims against source passages, usually with a human-labelled dataset or a separately evaluated model-based judge. Treating citation presence as proof of faithfulness would give misleading results.

The next useful step is to create labelled answer-evaluation examples and compare automated judgements with human assessments.
