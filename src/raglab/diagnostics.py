"""Rule-based diagnostics for individual RAG responses."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Literal
from raglab.answer_evaluation import evaluate_answer
from raglab.faithfulness import FaithfulnessEvaluation
from raglab.rag import RAGResponse

Severity = Literal["info", "warning", "error"]

@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    severity: Severity
    message: str
    evidence: dict[str, object]

@dataclass(frozen=True, slots=True)
class ResponseDiagnostics:
    question: str
    status: Literal["healthy", "needs_review", "failed"]
    diagnostics: tuple[Diagnostic, ...]

    def to_dict(self) -> dict[str, object]:
        return {"question": self.question, "status": self.status,
                "diagnostics": [asdict(item) for item in self.diagnostics]}

def diagnose_response(response: RAGResponse, *,
                      faithfulness: FaithfulnessEvaluation | None = None,
                      slow_threshold_ms: float = 2000.0) -> ResponseDiagnostics:
    """Report observable symptoms; findings are not proof of root cause."""
    if not isinstance(response, RAGResponse):
        raise TypeError("response must be a RAGResponse")
    if (isinstance(slow_threshold_ms, bool)
            or not isinstance(slow_threshold_ms, (int, float))
            or slow_threshold_ms <= 0):
        raise ValueError("slow_threshold_ms must be a positive number")
    findings: list[Diagnostic] = []
    if not response.retrieved:
        findings.append(Diagnostic("no_evidence_retrieved", "warning",
            "The retriever returned no evidence for this question.", {"retrieved_count": 0}))
    elif response.abstained:
        findings.append(Diagnostic("abstained_with_evidence", "warning",
            "The pipeline abstained despite retrieving evidence; inspect its relevance.",
            {"retrieved_count": len(response.retrieved)}))
    if not response.abstained and not response.citations:
        findings.append(Diagnostic("answer_without_citations", "error",
            "The response contains an answer but has no source citations.", {"citation_count": 0}))
    check = evaluate_answer(response)
    invalid = check.citation_validation.invalid_labels
    if invalid:
        findings.append(Diagnostic("invalid_citation_labels", "error",
            "The answer references labels not supplied to the generator.",
            {"invalid_labels": list(invalid)}))
    if (not response.abstained and response.citations
            and not check.citation_validation.referenced_labels):
        findings.append(Diagnostic("citations_not_used", "warning",
            "Evidence was supplied, but the answer used no citation labels.",
            {"available_labels": [c.label for c in response.citations]}))
    if faithfulness is not None:
        if faithfulness.contradicted_count:
            findings.append(Diagnostic("contradicted_claims", "error",
                "At least one claim was judged to conflict with the supplied evidence.",
                {"contradicted_count": faithfulness.contradicted_count,
                 "claim_count": faithfulness.claim_count}))
        if faithfulness.insufficient_count:
            findings.append(Diagnostic("claims_without_sufficient_evidence", "warning",
                "At least one claim was not established by the supplied evidence.",
                {"insufficient_count": faithfulness.insufficient_count,
                 "claim_count": faithfulness.claim_count}))
    if response.latency_ms >= slow_threshold_ms:
        findings.append(Diagnostic("high_pipeline_latency", "warning",
            "Pipeline latency exceeded the diagnostic threshold.",
            {"latency_ms": response.latency_ms, "threshold_ms": float(slow_threshold_ms)}))
    status = ("failed" if any(x.severity == "error" for x in findings)
              else "needs_review" if findings else "healthy")
    return ResponseDiagnostics(response.question, status, tuple(findings))
