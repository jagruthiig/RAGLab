"""Tests for claim-level faithfulness evaluation and judge validation."""

import json

import pytest

from raglab.faithfulness import (
    EvidenceItem,
    JudgeDecision,
    OpenAIClaimJudge,
    evaluate_response_faithfulness,
    extract_claims,
    load_human_claim_cases,
    validate_judge,
)
from raglab.rag import RAGResponse, SourceCitation


class FakeJudge:
    def __init__(self, decisions):
        self.decisions = decisions
        self.calls = []

    def judge_claim(self, claim, evidence):
        self.calls.append((claim, tuple(evidence)))
        return self.decisions[claim]


def test_extract_claims_removes_citation_labels():
    assert extract_claims("BM25 uses IDF [S1]. It normalizes length [S2].") == (
        "BM25 uses IDF.",
        "It normalizes length.",
    )


def test_extract_claims_rejects_non_string():
    with pytest.raises(TypeError, match="answer"):
        extract_claims(None)


def test_response_faithfulness_uses_cited_evidence_and_counts_verdicts():
    citations = (
        SourceCitation("S1", "chunk-1", "bm25.md", "BM25 uses term frequency."),
        SourceCitation("S2", "chunk-2", "other.md", "Other evidence."),
    )
    response = RAGResponse(
        "What is BM25?",
        "BM25 uses term frequency [S1]. It always beats dense retrieval [S2].",
        citations,
        (),
        False,
    )
    judge = FakeJudge(
        {
            "BM25 uses term frequency.": JudgeDecision("supported", "Directly stated."),
            "It always beats dense retrieval.": JudgeDecision(
                "insufficient", "No comparison is provided."
            ),
        }
    )

    result = evaluate_response_faithfulness(response, judge)

    assert result.claim_count == 2
    assert result.supported_count == 1
    assert result.insufficient_count == 1
    assert result.contradicted_count == 0
    assert result.faithfulness == pytest.approx(0.5)
    assert result.judgments[0].evidence_ids == ("chunk-1",)
    assert result.judgments[1].evidence_ids == ("chunk-2",)


def test_response_faithfulness_uses_all_evidence_without_inline_citations():
    citations = (SourceCitation("S1", "chunk-1", "notes.md", "Evidence."),)
    response = RAGResponse("Question?", "An uncited claim.", citations, (), False)
    judge = FakeJudge(
        {"An uncited claim.": JudgeDecision("insufficient", "Not established.")}
    )

    result = evaluate_response_faithfulness(response, judge)

    assert result.judgments[0].evidence_ids == ("chunk-1",)


def test_human_claim_dataset_loads_and_has_all_verdict_classes():
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "benchmark"
        / "claim_judgments.json"
    )
    cases = load_human_claim_cases(path)

    assert len(cases) == 9
    assert {case.human_verdict for case in cases} == {
        "supported",
        "contradicted",
        "insufficient",
    }


def test_claim_dataset_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "claims.json"
    case = {
        "id": "same",
        "claim": "Claim.",
        "human_verdict": "supported",
        "evidence": [{"id": "e1", "text": "Evidence."}],
    }
    path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_human_claim_cases(path)


def test_judge_validation_reports_accuracy_macro_f1_and_kappa():
    from raglab.faithfulness import HumanClaimCase

    cases = [
        HumanClaimCase("1", "Supported claim", (EvidenceItem("e1", "Evidence."),), "supported"),
        HumanClaimCase("2", "Contradicted claim", (EvidenceItem("e2", "Evidence."),), "contradicted"),
        HumanClaimCase("3", "Unknown claim", (EvidenceItem("e3", "Evidence."),), "insufficient"),
    ]
    judge = FakeJudge(
        {
            "Supported claim": JudgeDecision("supported", "Supported."),
            "Contradicted claim": JudgeDecision("supported", "Wrong."),
            "Unknown claim": JudgeDecision("insufficient", "Insufficient."),
        }
    )

    result = validate_judge(cases, judge)

    assert result.case_count == 3
    assert result.accuracy == pytest.approx(2 / 3)
    assert 0 <= result.macro_f1 <= 1
    assert result.cohen_kappa < 1
    assert result.disagreements == ("2",)
    assert result.confusion["contradicted"]["supported"] == 1


def test_judge_validation_rejects_empty_cases():
    with pytest.raises(ValueError, match="at least one"):
        validate_judge([], FakeJudge({}))


def test_evidence_item_validates_fields():
    with pytest.raises(ValueError, match="evidence id"):
        EvidenceItem("", "Some evidence.")
    with pytest.raises(ValueError, match="evidence text"):
        EvidenceItem("e1", " ")


def test_judge_decision_rejects_unknown_verdict():
    with pytest.raises(ValueError, match="verdict"):
        JudgeDecision("maybe", "Uncertain.")


def test_openai_judge_requires_optional_dependency(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "openai":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match="optional openai package"):
        OpenAIClaimJudge()
