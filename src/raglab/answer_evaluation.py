"""Structural checks for citations and generated RAG answers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from raglab.rag import RAGResponse, SourceCitation

_CITATION_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z0-9_-]*)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class CitationValidation:
    """Whether answer citation labels point to evidence supplied to the model."""

    referenced_labels: tuple[str, ...]
    valid_labels: tuple[str, ...]
    invalid_labels: tuple[str, ...]
    is_valid: bool


@dataclass(frozen=True, slots=True)
class AnswerEvaluation:
    """Simple structural answer metrics; these do not judge semantic faithfulness."""

    citation_validation: CitationValidation
    sentence_count: int
    cited_sentence_count: int
    citation_coverage: float
    citation_precision: float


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
    """Calculate citation-label precision and sentence-level citation coverage.

    Coverage is a heuristic: it counts sentences containing a recognised citation
    label. It does not establish that the cited passage supports the sentence.
    """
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
    citation_coverage = (
        cited_sentence_count / len(sentences) if sentences else 0.0
    )

    return AnswerEvaluation(
        citation_validation=validation,
        sentence_count=len(sentences),
        cited_sentence_count=cited_sentence_count,
        citation_coverage=citation_coverage,
        citation_precision=citation_precision,
    )
