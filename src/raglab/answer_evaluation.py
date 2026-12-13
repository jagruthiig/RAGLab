"""Structural and reference-based evaluation for generated RAG answers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from raglab.rag import RAGResponse, SourceCitation

_CITATION_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z0-9_-]*)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class CitationValidation:
    """Whether answer citation labels point to evidence supplied to the model."""

    referenced_labels: tuple[str, ...]
    valid_labels: tuple[str, ...]
    invalid_labels: tuple[str, ...]
    is_valid: bool


@dataclass(frozen=True, slots=True)
class AnswerEvaluation:
    """Structural answer metrics; these do not judge semantic faithfulness."""

    citation_validation: CitationValidation
    sentence_count: int
    cited_sentence_count: int
    citation_coverage: float
    citation_precision: float


@dataclass(frozen=True, slots=True)
class AnswerabilityCase:
    """A question labeled according to whether the corpus can answer it."""

    question: str
    answerable: bool
    split: str = "development"

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(self.answerable, bool):
            raise ValueError("answerable must be a boolean")
        if (
            not isinstance(self.split, str)
            or self.split not in {"train", "development", "test"}
        ):
            raise ValueError("split must be train, development, or test")


@dataclass(frozen=True, slots=True)
class AbstentionEvaluation:
    """Confusion counts and rates with unanswerable questions as the positive class."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    accuracy: float
    abstention_precision: float
    abstention_recall: float
    abstention_f1: float
    false_answer_rate: float
    false_abstention_rate: float


@dataclass(frozen=True, slots=True)
class RAGRunEvaluation:
    """Aggregated end-to-end checks for a batch of RAG responses."""

    metrics: Mapping[str, float]
    per_query: tuple[Mapping[str, object], ...]
    abstention: AbstentionEvaluation | None


@dataclass(frozen=True, slots=True)
class AnswerReferenceCase:
    """A question and a human-written reference answer for lexical comparison."""

    question: str
    reference_answer: str

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(self.reference_answer, str) or not self.reference_answer.strip():
            raise ValueError("reference_answer must be a non-empty string")


@dataclass(frozen=True, slots=True)
class AnswerRelevance:
    """Token-overlap comparison with a reference answer, not semantic judgement."""

    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
    """A human- or judge-assessed answer claim and its supporting chunk IDs."""

    claim: str
    is_supported: bool
    evidence_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GroundingEvaluation:
    """Claim-level support summary based on supplied assessments."""

    claim_count: int
    supported_claim_count: int
    unsupported_claims: tuple[str, ...]
    invalid_evidence_claims: tuple[str, ...]
    faithfulness: float


def _tokens(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


def validate_citations(
    answer: str,
    citations: Sequence[SourceCitation],
) -> CitationValidation:
    """Find citation labels in an answer and reject labels absent from its evidence."""
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")

    available = {citation.label for citation in citations}
    referenced = tuple(dict.fromkeys(_CITATION_PATTERN.findall(answer)))
    valid = tuple(label for label in referenced if label in available)
    invalid = tuple(label for label in referenced if label not in available)

    return CitationValidation(
        referenced_labels=referenced,
        valid_labels=valid,
        invalid_labels=invalid,
        is_valid=not invalid,
    )


def evaluate_answer(response: RAGResponse) -> AnswerEvaluation:
    """Calculate citation-label precision and sentence-level citation coverage."""
    validation = validate_citations(response.answer, response.citations)
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT.split(response.answer.strip())
        if sentence.strip()
    ]
    valid_label_set = set(validation.valid_labels)
    cited_sentence_count = sum(
        any(label in valid_label_set for label in _CITATION_PATTERN.findall(sentence))
        for sentence in sentences
    )

    referenced_count = len(validation.referenced_labels)
    citation_precision = (
        len(validation.valid_labels) / referenced_count if referenced_count else 0.0
    )
    citation_coverage = cited_sentence_count / len(sentences) if sentences else 0.0

    return AnswerEvaluation(
        citation_validation=validation,
        sentence_count=len(sentences),
        cited_sentence_count=cited_sentence_count,
        citation_coverage=citation_coverage,
        citation_precision=citation_precision,
    )


def load_answer_cases(path: str | Path) -> list[AnswerReferenceCase]:
    """Load question/reference-answer pairs from a small JSON evaluation dataset."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Answer dataset must contain a 'cases' list")

    cases: list[AnswerReferenceCase] = []
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each answer case must be an object")
        cases.append(
            AnswerReferenceCase(
                question=item.get("question"),
                reference_answer=item.get("reference_answer"),
            )
        )
    if not cases:
        raise ValueError("Answer dataset contains no cases")
    return cases



def load_answerability_cases(
    path: str | Path,
    *,
    split: str | None = None,
) -> list[AnswerabilityCase]:
    """Load answerability labels independently from retrieval relevance labels."""
    if split is not None and split not in {"train", "development", "test"}:
        raise ValueError("split must be train, development, or test")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Answerability dataset must contain a 'cases' list")
    cases = []
    case_ids: set[str] = set()
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each answerability case must be an object")
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Each answerability case needs a non-empty id")
        if case_id in case_ids:
            raise ValueError(f"Duplicate answerability case id: {case_id}")
        case_ids.add(case_id)
        case_split = item.get("split", "development")
        if (
            not isinstance(case_split, str)
            or case_split not in {"train", "development", "test"}
        ):
            raise ValueError(f"Case '{case_id}' has an invalid split")
        if split is not None and case_split != split:
            continue
        cases.append(
            AnswerabilityCase(
                question=item.get("question"),
                answerable=item.get("answerable"),
                split=case_split,
            )
        )
    if not cases:
        raise ValueError("Answerability dataset contains no cases")
    return cases


def evaluate_abstention(
    responses: Sequence[RAGResponse],
    cases: Sequence[AnswerabilityCase],
) -> AbstentionEvaluation:
    """Evaluate whether the pipeline abstains on unanswerable questions.

    Unanswerable is the positive class. A false answer is an unanswerable
    question for which the pipeline did not abstain; a false abstention is
    an answerable question for which it did abstain.
    """
    if not cases:
        raise ValueError("cases must contain at least one answerability case")
    if len(responses) != len(cases):
        raise ValueError("responses must contain one item per answerability case")

    tp = fp = fn = tn = 0
    for response, case in zip(responses, cases, strict=True):
        if response.question.strip() != case.question.strip():
            raise ValueError("responses must follow answerability case order")
        if not isinstance(response.abstained, bool):
            raise ValueError("response abstained flag must be a boolean")
        predicted_unanswerable = response.abstained
        actual_unanswerable = not case.answerable
        if predicted_unanswerable and actual_unanswerable:
            tp += 1
        elif predicted_unanswerable and not actual_unanswerable:
            fp += 1
        elif not predicted_unanswerable and actual_unanswerable:
            fn += 1
        else:
            tn += 1

    total = len(cases)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    unanswerable_count = tp + fn
    answerable_count = fp + tn
    return AbstentionEvaluation(
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        accuracy=(tp + tn) / total,
        abstention_precision=precision,
        abstention_recall=recall,
        abstention_f1=f1,
        false_answer_rate=fn / unanswerable_count if unanswerable_count else 0.0,
        false_abstention_rate=fp / answerable_count if answerable_count else 0.0,
    )



def evaluate_rag_run(
    responses: Sequence[RAGResponse],
    *,
    answerability_cases: Sequence[AnswerabilityCase] | None = None,
    reference_cases: Sequence[AnswerReferenceCase] = (),
) -> RAGRunEvaluation:
    """Evaluate answer structure, lexical relevance, abstention, and latency.

    Semantic faithfulness is deliberately not inferred from token overlap or
    citation presence; use evaluate_claim_support with reviewed assessments.
    """
    if not responses:
        raise ValueError("responses must contain at least one RAG response")

    reference_by_question: dict[str, AnswerReferenceCase] = {}
    for case in reference_cases:
        if case.question in reference_by_question:
            raise ValueError(f"Duplicate reference question: {case.question}")
        reference_by_question[case.question] = case

    coverage_values: list[float] = []
    precision_values: list[float] = []
    latencies: list[float] = []
    relevance_values: list[float] = []
    cited_response_count = 0
    valid_cited_response_count = 0
    per_query: list[Mapping[str, object]] = []

    for response in responses:
        if not isinstance(response.latency_ms, (int, float)):
            raise ValueError("response latency_ms must be numeric")
        if (
            isinstance(response.latency_ms, bool)
            or not math.isfinite(response.latency_ms)
            or response.latency_ms < 0
        ):
            raise ValueError("response latency_ms must be finite and non-negative")

        answer_metrics = evaluate_answer(response)
        coverage_values.append(answer_metrics.citation_coverage)
        precision_values.append(answer_metrics.citation_precision)
        latencies.append(float(response.latency_ms))

        has_citations = bool(answer_metrics.citation_validation.referenced_labels)
        if has_citations:
            cited_response_count += 1
            if answer_metrics.citation_validation.is_valid:
                valid_cited_response_count += 1

        relevance_f1: float | None = None
        reference = reference_by_question.get(response.question)
        if reference is not None and not response.abstained:
            relevance_f1 = answer_relevance(
                response.answer,
                reference.reference_answer,
            ).f1
            relevance_values.append(relevance_f1)

        per_query.append(
            {
                "question": response.question,
                "latency_ms": float(response.latency_ms),
                "abstained": response.abstained,
                "citation_coverage": answer_metrics.citation_coverage,
                "citation_precision": answer_metrics.citation_precision,
                "citations_valid": answer_metrics.citation_validation.is_valid,
                "answer_relevance_f1": relevance_f1,
            }
        )

    ordered_latencies = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(ordered_latencies)) - 1)
    metrics: dict[str, float] = {
        "citation_coverage_mean": sum(coverage_values) / len(coverage_values),
        "citation_precision_mean": sum(precision_values) / len(precision_values),
        "citation_validity_rate": (
            valid_cited_response_count / cited_response_count
            if cited_response_count else 0.0
        ),
        "mean_latency_ms": sum(latencies) / len(latencies),
        "p95_latency_ms": ordered_latencies[p95_index],
    }
    if relevance_values:
        metrics["answer_relevance_f1_mean"] = (
            sum(relevance_values) / len(relevance_values)
        )

    abstention = None
    if answerability_cases is not None:
        abstention = evaluate_abstention(responses, answerability_cases)
        metrics.update(
            {
                "abstention_accuracy": abstention.accuracy,
                "abstention_precision": abstention.abstention_precision,
                "abstention_recall": abstention.abstention_recall,
                "abstention_f1": abstention.abstention_f1,
                "false_answer_rate": abstention.false_answer_rate,
                "false_abstention_rate": abstention.false_abstention_rate,
            }
        )

    return RAGRunEvaluation(
        metrics=metrics,
        per_query=tuple(per_query),
        abstention=abstention,
    )


def answer_relevance(answer: str, reference_answer: str) -> AnswerRelevance:
    """Calculate token precision/recall/F1 against a reference answer.

    This is a lexical baseline: paraphrases can score poorly, and word overlap
    does not prove that an answer is correct or relevant.
    """
    if not isinstance(answer, str) or not isinstance(reference_answer, str):
        raise TypeError("answer and reference_answer must be strings")
    predicted = _tokens(answer)
    expected = _tokens(reference_answer)
    if not predicted or not expected:
        return AnswerRelevance(precision=0.0, recall=0.0, f1=0.0)

    predicted_counts: dict[str, int] = {}
    expected_counts: dict[str, int] = {}
    for token in predicted:
        predicted_counts[token] = predicted_counts.get(token, 0) + 1
    for token in expected:
        expected_counts[token] = expected_counts.get(token, 0) + 1

    overlap = sum(
        min(count, expected_counts.get(token, 0))
        for token, count in predicted_counts.items()
    )
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return AnswerRelevance(precision, recall, f1)


def evaluate_claim_support(
    response: RAGResponse,
    assessments: Sequence[ClaimAssessment],
) -> GroundingEvaluation:
    """Summarise claim support labels and verify referenced evidence chunk IDs.

    Assessments must come from human review or a separately validated judge. This
    function checks the assessment record; it does not decide entailment itself.
    """
    if not assessments:
        raise ValueError("assessments must contain at least one claim")

    available_chunk_ids = {citation.chunk_id for citation in response.citations}
    unsupported: list[str] = []
    invalid_evidence: list[str] = []
    supported_count = 0

    for assessment in assessments:
        if not assessment.claim.strip():
            raise ValueError("claim text cannot be empty")
        if not isinstance(assessment.is_supported, bool):
            raise ValueError("is_supported must be a boolean")
        evidence_is_valid = bool(assessment.evidence_chunk_ids) and all(
            chunk_id in available_chunk_ids for chunk_id in assessment.evidence_chunk_ids
        )
        if assessment.evidence_chunk_ids and not evidence_is_valid:
            invalid_evidence.append(assessment.claim)
        elif assessment.is_supported and not assessment.evidence_chunk_ids:
            invalid_evidence.append(assessment.claim)

        if assessment.is_supported and evidence_is_valid:
            supported_count += 1
        else:
            unsupported.append(assessment.claim)

    return GroundingEvaluation(
        claim_count=len(assessments),
        supported_claim_count=supported_count,
        unsupported_claims=tuple(unsupported),
        invalid_evidence_claims=tuple(invalid_evidence),
        faithfulness=supported_count / len(assessments),
    )


def compare_answer_runs(
    runs: Mapping[str, Sequence[RAGResponse]],
    cases: Sequence[AnswerReferenceCase],
) -> dict[str, dict[str, float]]:
    """Compare named answer runs against the same ordered reference cases."""
    if not runs:
        raise ValueError("runs cannot be empty")
    if not cases:
        raise ValueError("cases cannot be empty")

    comparisons: dict[str, dict[str, float]] = {}
    for name, responses in runs.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("run names must be non-empty strings")
        if len(responses) != len(cases):
            raise ValueError(f"Run '{name}' must contain one response per case")

        relevance_scores: list[AnswerRelevance] = []
        citation_scores: list[AnswerEvaluation] = []
        for response, case in zip(responses, cases, strict=True):
            if response.question.strip() != case.question.strip():
                raise ValueError(f"Run '{name}' responses must follow benchmark question order")
            # Citation labels are evaluation metadata, not part of the answer text.
            answer_text = _CITATION_PATTERN.sub("", response.answer)
            relevance_scores.append(answer_relevance(answer_text, case.reference_answer))
            citation_scores.append(evaluate_answer(response))

        count = len(cases)
        comparisons[name] = {
            "answer_precision": sum(score.precision for score in relevance_scores) / count,
            "answer_recall": sum(score.recall for score in relevance_scores) / count,
            "answer_f1": sum(score.f1 for score in relevance_scores) / count,
            "citation_precision": (
                sum(score.citation_precision for score in citation_scores) / count
            ),
            "citation_coverage": sum(score.citation_coverage for score in citation_scores) / count,
        }
    return comparisons
