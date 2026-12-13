"""Tests for structural, reference-based and claim-level answer evaluation."""

import json

import pytest

from raglab.answer_evaluation import (
    AnswerReferenceCase,
    AnswerabilityCase,
    ClaimAssessment,
    answer_relevance,
    compare_answer_runs,
    evaluate_abstention,
    evaluate_answer,
    evaluate_rag_run,
    evaluate_claim_support,
    load_answer_cases,
    load_answerability_cases,
    validate_citations,
)
from raglab.rag import RAGResponse, SourceCitation


@pytest.fixture
def citations():
    return (
        SourceCitation("S1", "chunk-1", "bm25.md", "BM25 uses term frequency."),
        SourceCitation("S2", "chunk-2", "metrics.md", "Recall measures relevant results found."),
    )


def make_response(answer, citations):
    return RAGResponse(
        question="What is BM25?",
        answer=answer,
        citations=citations,
        retrieved=(),
        abstained=False,
    )


def test_valid_citations_are_recognised(citations):
    result = validate_citations("BM25 uses term frequency [S1].", citations)
    assert result.referenced_labels == ("S1",)
    assert result.valid_labels == ("S1",)
    assert result.invalid_labels == ()
    assert result.is_valid is True


def test_unknown_citation_labels_are_reported(citations):
    result = validate_citations("Claim [S9] and another [S1].", citations)
    assert result.valid_labels == ("S1",)
    assert result.invalid_labels == ("S9",)
    assert result.is_valid is False


def test_duplicate_labels_are_counted_once(citations):
    result = validate_citations("[S1] supports this. [S1] supports that.", citations)
    assert result.referenced_labels == ("S1",)


def test_answer_evaluation_calculates_coverage_and_precision(citations):
    response = make_response(
        "BM25 uses term frequency [S1]. Recall measures relevant results. "
        "This claim has a missing source [S8].",
        citations,
    )
    result = evaluate_answer(response)
    assert result.sentence_count == 3
    assert result.cited_sentence_count == 1
    assert result.citation_coverage == pytest.approx(1 / 3)
    assert result.citation_precision == pytest.approx(0.5)
    assert result.citation_validation.invalid_labels == ("S8",)


def test_answer_without_citations_has_zero_metrics(citations):
    result = evaluate_answer(make_response("No citation here.", citations))
    assert result.citation_coverage == 0.0
    assert result.citation_precision == 0.0
    assert result.citation_validation.is_valid is True


def test_validate_citations_requires_string_answer(citations):
    with pytest.raises(TypeError, match="answer"):
        validate_citations(None, citations)


def test_reference_case_validates_fields():
    assert AnswerReferenceCase("Question?", "Reference answer").question == "Question?"
    with pytest.raises(ValueError, match="reference_answer"):
        AnswerReferenceCase("Question?", "")


def test_load_answer_cases(tmp_path):
    dataset = tmp_path / "answers.json"
    dataset.write_text(
        '{"cases":[{"question":"What is BM25?","reference_answer":"A ranking method."}]}',
        encoding="utf-8",
    )
    cases = load_answer_cases(dataset)
    assert cases == [AnswerReferenceCase("What is BM25?", "A ranking method.")]


def test_answer_relevance_token_f1():
    result = answer_relevance(
        "BM25 ranks documents using term frequency.",
        "BM25 ranks documents using term frequency and IDF.",
    )
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(3 / 4)
    assert result.f1 == pytest.approx(6 / 7)


def test_answer_relevance_handles_empty_text():
    assert answer_relevance("", "expected words").f1 == 0.0


def test_claim_support_reports_unsupported_and_invalid_evidence(citations):
    response = make_response("An answer.", citations)
    result = evaluate_claim_support(
        response,
        [
            ClaimAssessment("BM25 uses term frequency.", True, ("chunk-1",)),
            ClaimAssessment("BM25 uses neural embeddings.", False, ("chunk-9",)),
        ],
    )
    assert result.claim_count == 2
    assert result.supported_claim_count == 1
    assert result.faithfulness == 0.5
    assert result.unsupported_claims == ("BM25 uses neural embeddings.",)
    assert result.invalid_evidence_claims == ("BM25 uses neural embeddings.",)


def test_claim_support_requires_assessments(citations):
    with pytest.raises(ValueError, match="at least one"):
        evaluate_claim_support(make_response("Answer", citations), [])


def test_compare_answer_runs_uses_same_ordered_cases(citations):
    from raglab.answer_evaluation import AnswerReferenceCase

    cases = [AnswerReferenceCase("What is BM25?", "BM25 uses term frequency.")]
    response = make_response("BM25 uses term frequency [S1].", citations)
    results = compare_answer_runs({"hybrid": [response]}, cases)
    assert results["hybrid"]["answer_f1"] == pytest.approx(1.0)
    assert results["hybrid"]["citation_coverage"] == pytest.approx(1.0)


def test_compare_answer_runs_rejects_wrong_question_order(citations):
    from raglab.answer_evaluation import AnswerReferenceCase

    cases = [AnswerReferenceCase("Expected question?", "Reference answer")]
    response = make_response("Some answer", citations)
    with pytest.raises(ValueError, match="question order"):
        compare_answer_runs({"dense": [response]}, cases)


def test_claim_marked_supported_without_evidence_is_not_counted(citations):
    response = make_response("An answer.", citations)
    result = evaluate_claim_support(
        response,
        [ClaimAssessment("Unsupported claim.", True)],
    )
    assert result.faithfulness == 0.0
    assert result.unsupported_claims == ("Unsupported claim.",)
    assert result.invalid_evidence_claims == ("Unsupported claim.",)


def test_abstention_metrics_distinguish_false_answers_and_false_abstentions():
    cases = [
        AnswerabilityCase("Answerable one?", True),
        AnswerabilityCase("Unanswerable one?", False),
        AnswerabilityCase("Answerable two?", True),
        AnswerabilityCase("Unanswerable two?", False),
    ]
    responses = [
        RAGResponse(cases[0].question, "Answer [S1].", (), (), False),
        RAGResponse(cases[1].question, "I don't know.", (), (), True),
        RAGResponse(cases[2].question, "I don't know.", (), (), True),
        RAGResponse(cases[3].question, "Unsupported guess.", (), (), False),
    ]

    result = evaluate_abstention(responses, cases)

    assert (result.true_positive, result.false_positive) == (1, 1)
    assert (result.false_negative, result.true_negative) == (1, 1)
    assert result.accuracy == pytest.approx(0.5)
    assert result.abstention_precision == pytest.approx(0.5)
    assert result.abstention_recall == pytest.approx(0.5)
    assert result.abstention_f1 == pytest.approx(0.5)
    assert result.false_answer_rate == pytest.approx(0.5)
    assert result.false_abstention_rate == pytest.approx(0.5)


def test_abstention_evaluation_rejects_mismatched_question_order():
    cases = [AnswerabilityCase("Expected?", False)]
    responses = [RAGResponse("Different?", "Answer", (), (), False)]
    with pytest.raises(ValueError, match="case order"):
        evaluate_abstention(responses, cases)


def test_load_answerability_cases_supports_split_filtering(tmp_path):
    path = tmp_path / "answerability.json"
    path.write_text(
        json.dumps({
            "cases": [
                {"id": "q1", "question": "Q1?", "answerable": True, "split": "development"},
                {"id": "q2", "question": "Q2?", "answerable": False, "split": "test"},
            ]
        }),
        encoding="utf-8",
    )

    cases = load_answerability_cases(path, split="development")

    assert cases == [AnswerabilityCase("Q1?", True, "development")]
    with pytest.raises(ValueError, match="no cases"):
        load_answerability_cases(path, split="train")


def test_repository_answerability_dataset_loads():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cases = load_answerability_cases(root / "data" / "benchmark" / "answerability_cases.json")

    assert len(cases) == 6
    assert sum(case.answerable for case in cases) == 3
    assert sum(not case.answerable for case in cases) == 3


def test_integrated_rag_evaluation_combines_quality_abstention_and_latency(citations):
    answerable = "What signals does BM25 use?"
    unanswerable = "Who founded the company?"
    responses = [
        RAGResponse(
            answerable,
            "BM25 uses term frequency [S1].",
            citations[:1],
            (),
            False,
            10.0,
        ),
        RAGResponse(
            unanswerable,
            "The documents do not contain that information.",
            (),
            (),
            True,
            20.0,
        ),
    ]
    result = evaluate_rag_run(
        responses,
        answerability_cases=[
            AnswerabilityCase(answerable, True),
            AnswerabilityCase(unanswerable, False),
        ],
        reference_cases=[
            AnswerReferenceCase(answerable, "BM25 uses term frequency"),
        ],
    )

    assert result.metrics["mean_latency_ms"] == pytest.approx(15.0)
    assert result.metrics["p95_latency_ms"] == pytest.approx(20.0)
    assert result.metrics["citation_validity_rate"] == pytest.approx(1.0)
    assert result.metrics["answer_relevance_f1_mean"] > 0
    assert result.metrics["abstention_f1"] == pytest.approx(1.0)
    assert result.metrics["false_answer_rate"] == pytest.approx(0.0)
    assert result.metrics["false_abstention_rate"] == pytest.approx(0.0)
    assert len(result.per_query) == 2
    assert result.abstention is not None


def test_integrated_rag_evaluation_rejects_invalid_latency():
    response = RAGResponse("Question?", "Answer", (), (), False, float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        evaluate_rag_run([response])


def test_integrated_rag_evaluation_requires_matching_answerability_order():
    response = RAGResponse("Actual?", "Answer", (), (), False, 1.0)
    with pytest.raises(ValueError, match="case order"):
        evaluate_rag_run(
            [response],
            answerability_cases=[AnswerabilityCase("Expected?", True)],
        )
