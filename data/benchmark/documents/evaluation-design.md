# Retrieval evaluation design

A retrieval benchmark pairs realistic user questions with relevance judgments prepared independently of the systems being compared. Judgments can be assigned at the document, passage, or chunk level, depending on what the evaluation is intended to measure.

A development set is useful for debugging and selecting parameters. A held-out test set should remain untouched during tuning and should be used only for final evaluation.

Queries from the same source material can be highly correlated. Splitting near-duplicate questions across development and test sets can make test performance look better than it generalizes.

A useful benchmark includes different query styles, including exact terminology, paraphrases, multi-document questions, and questions whose answer is not present in the corpus. Unanswerable questions need explicit labels so abstention can be evaluated separately from retrieval failure.
