"""Tests for retrieval evaluation metrics."""

import math

import pytest

from raglab.chunking import Chunk
from raglab.evaluation import (
    EvaluationCase,
    PassageEvaluationCase,
    PassageJudgment,
    SourceEvaluationCase,
    evaluate_retriever,
    evaluate_retriever_by_source,
    evaluate_retriever_by_passage,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from raglab.vector_store import SearchResult


def make_result(chunk_id: str) -> SearchResult:
    text = f"chunk {chunk_id}"
    chunk = Chunk(
        id=chunk_id,
        document_id="doc-1",
        text=text,
        metadata={"source": "notes.txt"},
        start_char=0,
        end_char=len(text),
    )
    return SearchResult(chunk=chunk, score=1.0)


class FakeRetriever:
    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings
        self.requested_top_k: list[int] = []

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        self.requested_top_k.append(top_k)
        return [make_result(item) for item in self.rankings.get(query, [])[:top_k]]


def test_recall_at_k_counts_relevant_chunks_in_top_k() -> None:
    assert recall_at_k(["a", "x", "b"], {"a", "b", "c"}, 2) == pytest.approx(1 / 3)


def test_reciprocal_rank_uses_first_relevant_result() -> None:
    assert reciprocal_rank(["x", "a", "b"], {"a", "b"}) == pytest.approx(0.5)


def test_reciprocal_rank_is_zero_when_no_relevant_result_is_found() -> None:
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_rewards_relevant_chunks_at_higher_positions() -> None:
    relevance = {"best": 3, "useful": 1}
    good = ndcg_at_k(["best", "useful"], relevance, 2)
    poor = ndcg_at_k(["useful", "best"], relevance, 2)

    assert good == pytest.approx(1.0)
    assert good > poor


def test_evaluate_retriever_returns_mean_metrics() -> None:
    retriever = FakeRetriever(
        {
            "first": ["a", "x", "b"],
            "second": ["y", "c"],
        }
    )
    cases = [
        EvaluationCase("first", {"a": 2, "b": 1}),
        EvaluationCase("second", {"c": 1}),
    ]

    metrics = evaluate_retriever(retriever, cases, ks=(1, 2, 3))

    assert metrics["recall@1"] == pytest.approx(0.25)
    assert metrics["recall@2"] == pytest.approx(0.75)
    assert metrics["recall@3"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    first_ndcg = (3 + 1 / 2) / (3 + 1 / 1.584962500721156)
    second_ndcg = 1 / 1.584962500721156
    assert metrics["ndcg@3"] == pytest.approx((first_ndcg + second_ndcg) / 2)
    assert retriever.requested_top_k == [3, 3]


def test_duplicate_retrieved_ids_do_not_inflate_metrics() -> None:
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 2) == pytest.approx(0.5)


@pytest.mark.parametrize("k", [0, -1])
def test_metrics_reject_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="k"):
        recall_at_k(["a"], {"a"}, k)
    with pytest.raises(ValueError, match="k"):
        ndcg_at_k(["a"], {"a": 1}, k)


def test_evaluation_case_requires_relevant_chunks() -> None:
    with pytest.raises(ValueError, match="relevance"):
        EvaluationCase("query", {})


def test_evaluator_requires_cases_and_valid_ks() -> None:
    retriever = FakeRetriever({})
    with pytest.raises(ValueError, match="cases"):
        evaluate_retriever(retriever, [])
    with pytest.raises(ValueError, match="ks"):
        evaluate_retriever(retriever, [EvaluationCase("q", {"a": 1})], ks=(1, 1))


def test_relevance_grades_must_be_valid() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        EvaluationCase("q", {"a": -1})
    with pytest.raises(ValueError, match="positive"):
        EvaluationCase("q", {"a": 0})


def test_ndcg_rejects_invalid_grades() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ndcg_at_k(["a"], {"a": -1}, 1)


def test_empty_retrieval_has_zero_metrics() -> None:
    metrics = evaluate_retriever(
        FakeRetriever({}),
        [EvaluationCase("q", {"a": 1})],
        ks=(1,),
    )

    assert metrics == {"recall@1": 0.0, "ndcg@1": 0.0, "mrr": 0.0}


def test_mrr_is_reciprocal_of_first_relevant_rank() -> None:
    assert math.isclose(reciprocal_rank(["x", "y", "z"], {"z"}), 1 / 3)


def test_ndcg_rejects_boolean_relevance_grade() -> None:
    with pytest.raises(ValueError, match="non-negative integers"):
        ndcg_at_k(["a"], {"a": True}, 1)



def test_source_evaluation_counts_each_source_only_once():
    class SourceRetriever:
        def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
            sources = ["alpha.md", "alpha.md", "beta.md"]
            return [
                SearchResult(
                    chunk=Chunk(
                        id=f"chunk-{index}",
                        document_id=source,
                        text=source,
                        metadata={"source": source},
                        start_char=0,
                        end_char=len(source),
                    ),
                    score=1.0,
                )
                for index, source in enumerate(sources[:top_k])
            ]

    metrics = evaluate_retriever_by_source(
        SourceRetriever(),
        [SourceEvaluationCase("find alpha", {"alpha.md": 3, "beta.md": 1})],
        ks=(1, 2, 3),
    )

    assert metrics["source_recall@1"] == pytest.approx(0.5)
    assert metrics["source_recall@2"] == pytest.approx(1.0)
    assert metrics["source_recall@3"] == pytest.approx(1.0)
    assert metrics["source_mrr"] == pytest.approx(1.0)
    assert metrics["source_ndcg@2"] == pytest.approx(1.0)


def test_source_evaluator_requires_cases_and_valid_ks():
    with pytest.raises(ValueError, match="cases"):
        evaluate_retriever_by_source(FakeRetriever({}), [])
    with pytest.raises(ValueError, match="ks"):
        evaluate_retriever_by_source(
            FakeRetriever({}), [SourceEvaluationCase("q", {"a.md": 1})], ks=(1, 1)
        )



def test_source_and_passage_evaluators_reject_non_positive_candidate_pool():
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retriever_by_source(
            FakeRetriever({}),
            [SourceEvaluationCase("q", {"a.md": 1})],
            ks=(1, 3),
            candidate_k=0,
        )
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retriever_by_passage(
            FakeRetriever({}),
            [
                PassageEvaluationCase(
                    "q", (PassageJudgment("p", "notes.txt", 0, 2, 1),)
                )
            ],
            ks=(1, 3),
            candidate_k=0,
        )



def test_passage_evaluation_counts_evidence_spans_once():
    class PassageRetriever:
        def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
            chunks = [
                ("c1", "notes.md", 0, 12),
                ("c2", "notes.md", 8, 20),
                ("c3", "other.md", 0, 10),
            ]
            return [
                SearchResult(
                    chunk=Chunk(
                        id=chunk_id,
                        document_id=source,
                        text="x" * (end - start),
                        metadata={"source": source},
                        start_char=start,
                        end_char=end,
                    ),
                    score=1.0,
                )
                for chunk_id, source, start, end in chunks[:top_k]
            ]

    case = PassageEvaluationCase(
        "find evidence",
        (
            PassageJudgment("p1", "notes.md", 5, 15, 3),
            PassageJudgment("p2", "other.md", 0, 8, 1),
        ),
    )
    metrics = evaluate_retriever_by_passage(
        PassageRetriever(), [case], ks=(1, 2, 3)
    )

    assert metrics["passage_recall@1"] == pytest.approx(0.5)
    assert metrics["passage_recall@2"] == pytest.approx(1.0)
    assert metrics["passage_mrr"] == pytest.approx(1.0)
    assert metrics["passage_ndcg@2"] == pytest.approx(1.0)


def test_passage_evaluator_rejects_duplicate_passage_ids():
    with pytest.raises(ValueError, match="unique"):
        PassageEvaluationCase(
            "q",
            (
                PassageJudgment("same", "a.md", 0, 2, 1),
                PassageJudgment("same", "b.md", 0, 2, 1),
            ),
        )


def test_passage_coverage_merges_overlapping_chunks_without_double_counting():
    class CoverageRetriever:
        def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
            spans = [(0, 5), (3, 8), (8, 10)]
            return [
                SearchResult(
                    chunk=Chunk(
                        id=f"part-{index}",
                        document_id="notes.md",
                        text="x" * (end - start),
                        metadata={"source": "notes.md"},
                        start_char=start,
                        end_char=end,
                    ),
                    score=1.0,
                )
                for index, (start, end) in enumerate(spans[:top_k])
            ]

    case = PassageEvaluationCase(
        "find complete evidence",
        (PassageJudgment("whole", "notes.md", 0, 10, 3),),
    )
    metrics = evaluate_retriever_by_passage(
        CoverageRetriever(), [case], ks=(1, 2, 3)
    )

    assert metrics["passage_coverage@1"] == pytest.approx(0.5)
    # [0, 5] + [3, 8] covers eight distinct characters, not ten.
    assert metrics["passage_coverage@2"] == pytest.approx(0.8)
    assert metrics["passage_coverage@3"] == pytest.approx(1.0)
    assert metrics["passage_complete_recall@1"] == 0.0
    assert metrics["passage_complete_recall@2"] == 0.0
    assert metrics["passage_complete_recall@3"] == 1.0


def test_passage_coverage_ignores_chunks_from_other_sources():
    class WrongSourceRetriever:
        def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
            chunk = Chunk(
                id="wrong-source",
                document_id="other.md",
                text="x" * 10,
                metadata={"source": "other.md"},
                start_char=0,
                end_char=10,
            )
            return [SearchResult(chunk=chunk, score=1.0)]

    case = PassageEvaluationCase(
        "q", (PassageJudgment("p", "notes.md", 0, 10, 1),)
    )
    metrics = evaluate_retriever_by_passage(
        WrongSourceRetriever(), [case], ks=(1,)
    )

    assert metrics["passage_coverage@1"] == 0.0
    assert metrics["passage_complete_recall@1"] == 0.0
