"""Claim-level semantic faithfulness checks and judge validation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from raglab.rag import RAGResponse

Verdict = Literal["supported", "contradicted", "insufficient"]
_VERDICTS = {"supported", "contradicted", "insufficient"}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITATION_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z0-9_-]*)\]")


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """A passage made available to a claim judge."""

    id: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("evidence id must be a non-empty string")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("evidence text must be a non-empty string")


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    """A judge verdict with a short explanation."""

    verdict: Verdict
    explanation: str

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, str) or self.verdict not in _VERDICTS:
            raise ValueError("verdict must be supported, contradicted, or insufficient")
        if not isinstance(self.explanation, str):
            raise ValueError("explanation must be a string")


class ClaimJudge(Protocol):
    """Interface for human, deterministic, or model-based claim judges."""

    def judge_claim(
        self,
        claim: str,
        evidence: Sequence[EvidenceItem],
    ) -> JudgeDecision: ...


@dataclass(frozen=True, slots=True)
class ClaimJudgment:
    """One answer claim evaluated against the evidence supplied to the judge."""

    claim: str
    verdict: Verdict
    explanation: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FaithfulnessEvaluation:
    """Claim-level verdict counts and supported-claim rate."""

    claim_count: int
    supported_count: int
    contradicted_count: int
    insufficient_count: int
    faithfulness: float
    judgments: tuple[ClaimJudgment, ...]


@dataclass(frozen=True, slots=True)
class HumanClaimCase:
    """A human-labelled claim/evidence pair for validating an automated judge."""

    id: str
    claim: str
    evidence: tuple[EvidenceItem, ...]
    human_verdict: Verdict


@dataclass(frozen=True, slots=True)
class JudgeValidation:
    """Agreement between an automated judge and human claim labels."""

    case_count: int
    accuracy: float
    macro_f1: float
    cohen_kappa: float
    confusion: Mapping[str, Mapping[str, int]]
    disagreements: tuple[str, ...]


def _clean_claim_sentence(sentence: str) -> str:
    without_citations = _CITATION_PATTERN.sub("", sentence)
    return re.sub(r"\s+([.!?])", r"\1", without_citations).strip(" \\t-")


def extract_claims(answer: str) -> tuple[str, ...]:
    """Split an answer into sentence-sized claim candidates.

    This is intentionally a simple baseline. It does not resolve conjunctions,
    conditionals, or multiple factual claims inside one sentence.
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    return tuple(
        claim
        for sentence in _SENTENCE_SPLIT.split(answer.strip())
        if (claim := _clean_claim_sentence(sentence))
    )


def evaluate_response_faithfulness(
    response: RAGResponse,
    judge: ClaimJudge,
) -> FaithfulnessEvaluation:
    """Judge each answer sentence against the response's retrieved evidence."""
    claims = extract_claims(response.answer)
    if not claims:
        raise ValueError("response answer contains no claim candidates")

    citations_by_label = {citation.label: citation for citation in response.citations}
    judgments: list[ClaimJudgment] = []
    for claim in claims:
        original_sentence = next(
            (
                sentence.strip()
                for sentence in _SENTENCE_SPLIT.split(response.answer.strip())
                if claim == _clean_claim_sentence(sentence)
            ),
            claim,
        )
        labels = tuple(dict.fromkeys(_CITATION_PATTERN.findall(original_sentence)))
        selected = [citations_by_label[label] for label in labels if label in citations_by_label]
        evidence_citations = selected or list(response.citations)
        evidence = tuple(
            EvidenceItem(citation.chunk_id, citation.text)
            for citation in evidence_citations
        )
        decision = judge.judge_claim(claim, evidence)
        if not isinstance(decision, JudgeDecision):
            raise TypeError("judge_claim must return a JudgeDecision")
        judgments.append(
            ClaimJudgment(
                claim=claim,
                verdict=decision.verdict,
                explanation=decision.explanation,
                evidence_ids=tuple(item.id for item in evidence),
            )
        )

    supported = sum(item.verdict == "supported" for item in judgments)
    contradicted = sum(item.verdict == "contradicted" for item in judgments)
    insufficient = sum(item.verdict == "insufficient" for item in judgments)
    return FaithfulnessEvaluation(
        claim_count=len(judgments),
        supported_count=supported,
        contradicted_count=contradicted,
        insufficient_count=insufficient,
        faithfulness=supported / len(judgments),
        judgments=tuple(judgments),
    )


def load_human_claim_cases(path: str | Path) -> list[HumanClaimCase]:
    """Load a small human-labelled claim/evidence validation dataset."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Claim dataset must contain a 'cases' list")
    cases: list[HumanClaimCase] = []
    seen: set[str] = set()
    for item in data["cases"]:
        if not isinstance(item, dict):
            raise ValueError("Each claim case must be an object")
        case_id = item.get("id")
        claim = item.get("claim")
        verdict = item.get("human_verdict")
        raw_evidence = item.get("evidence")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError("Each claim case needs a unique non-empty id")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(f"Claim case '{case_id}' needs a non-empty claim")
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            raise ValueError(f"Claim case '{case_id}' has an invalid human_verdict")
        if not isinstance(raw_evidence, list) or not raw_evidence:
            raise ValueError(f"Claim case '{case_id}' needs evidence")
        evidence = tuple(
            EvidenceItem(id=entry.get("id"), text=entry.get("text"))
            for entry in raw_evidence
            if isinstance(entry, dict)
        )
        if len(evidence) != len(raw_evidence):
            raise ValueError(f"Claim case '{case_id}' has malformed evidence")
        seen.add(case_id)
        cases.append(HumanClaimCase(case_id, claim, evidence, verdict))
    if not cases:
        raise ValueError("Claim dataset contains no cases")
    return cases


def validate_judge(
    cases: Sequence[HumanClaimCase],
    judge: ClaimJudge,
) -> JudgeValidation:
    """Compare model verdicts with human labels using accuracy, macro-F1 and kappa."""
    if not cases:
        raise ValueError("cases must contain at least one human-labelled case")

    labels = ("supported", "contradicted", "insufficient")
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    disagreements: list[str] = []

    for case in cases:
        decision = judge.judge_claim(case.claim, case.evidence)
        if not isinstance(decision, JudgeDecision):
            raise TypeError("judge_claim must return a JudgeDecision")
        actual = case.human_verdict
        predicted = decision.verdict
        confusion[actual][predicted] += 1
        if actual != predicted:
            disagreements.append(case.id)

    total = len(cases)
    accuracy = sum(
        confusion[label][label] for label in labels
    ) / total

    f1_values: list[float] = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    macro_f1 = sum(f1_values) / len(labels)

    expected = sum(
        sum(confusion[actual][predicted] for actual in labels)
        * sum(confusion[predicted][actual] for actual in labels)
        for predicted in labels
    ) / (total * total)
    observed = accuracy
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0

    return JudgeValidation(
        case_count=total,
        accuracy=accuracy,
        macro_f1=macro_f1,
        cohen_kappa=kappa,
        confusion=confusion,
        disagreements=tuple(disagreements),
    )


class OpenAIClaimJudge:
    """Optional JSON-output judge adapter; validate it against human labels first."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI claim judging requires the optional openai package. "
                "Install it with pip install -e '.[generation]'."
            ) from exc
        self.model = model
        self._client = OpenAI(api_key=api_key)

    def judge_claim(
        self,
        claim: str,
        evidence: Sequence[EvidenceItem],
    ) -> JudgeDecision:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        payload = {
            "claim": claim,
            "evidence": [{"id": item.id, "text": item.text} for item in evidence],
        }
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Assess only whether the supplied evidence supports the claim. "
                        "Return JSON with verdict (supported, contradicted, or insufficient) "
                        "and a concise explanation. Use supported only when the evidence "
                        "directly entails the claim. Use contradicted when evidence conflicts "
                        "with it. Use insufficient when evidence does not settle it. "
                        "Do not use outside knowledge."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The judge returned no JSON content")
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("The judge returned invalid JSON") from exc
        verdict = result.get("verdict") if isinstance(result, dict) else None
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            raise ValueError("The judge returned an invalid verdict")
        explanation = result.get("explanation", "")
        if not isinstance(explanation, str):
            raise ValueError("The judge explanation must be a string")
        return JudgeDecision(verdict, explanation)
