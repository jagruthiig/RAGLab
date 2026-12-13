"""Tests for experiment records and per-query failure analysis."""

import json

import pytest

from raglab.chunking import Chunk
from raglab.evaluation import (
    EvaluationCase,
    PassageEvaluationCase,
    PassageJudgment,
    SourceEvaluationCase,
)
from raglab.experiments import (
    diagnose_experiment,
    load_experiment_history,
    run_experiment,
    run_repeated_experiment,
    save_experiment,
)
from raglab.vector_store import SearchResult


def make_chunk(chunk_id: str, source: str) -> Chunk:
    text = f"Evidence from {source}"
    return Chunk(
        id=chunk_id,
        document_id=f"doc-{source}",
        text=text,
        metadata={"source": source},
        start_char=0,
        end_char=len(text),
    )


class FakeRetriever:
    def __init__(self, chunks: list[Chunk], ranking: list[str]) -> None:
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.ranking = ranking

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return [
            SearchResult(self.chunks[chunk_id], float(len(self.ranking) - rank))
            for rank, chunk_id in enumerate(self.ranking[:top_k])
        ]


def test_run_experiment_records_metrics_and_missed_chunks() -> None:
    chunks = [make_chunk("a", "a.md"), make_chunk("b", "b.md")]
    retriever = FakeRetriever(chunks, ["b", "a"])
    cases = [EvaluationCase("find a", {"a": 3, "b": 1})]

    result = run_experiment("bm25-baseline", retriever, cases, ks=(1, 2))

    assert result.name == "bm25-baseline"
    assert result.metrics["recall@1"] == 0.5
    assert result.metrics["recall@2"] == 1.0
    assert result.query_results[0].missed_relevant_chunk_ids == ()
    assert result.query_results[0].retrieved[0]["source"] == "b.md"
    assert result.metrics["mean_latency_ms"] >= 0


def test_run_experiment_identifies_retrieval_failure() -> None:
    chunks = [make_chunk("a", "a.md"), make_chunk("b", "b.md")]
    retriever = FakeRetriever(chunks, ["b"])
    cases = [EvaluationCase("find a", {"a": 3})]

    result = run_experiment("incomplete", retriever, cases, ks=(1,))

    assert result.query_results[0].missed_relevant_chunk_ids == ("a",)
    assert result.query_results[0].metrics["recall@1"] == 0.0


def test_save_and_load_experiment_history(tmp_path) -> None:
    chunks = [make_chunk("a", "a.md")]
    result = run_experiment(
        "test-run",
        FakeRetriever(chunks, ["a"]),
        [EvaluationCase("q", {"a": 1})],
        ks=(1,),
        config={"model": "fake-model", "top_k": 1},
    )

    saved_path = save_experiment(result, tmp_path)
    history = load_experiment_history(tmp_path)

    assert saved_path.exists()
    assert json.loads(saved_path.read_text(encoding="utf-8"))["run_id"] == result.run_id
    assert len(history) == 1
    assert history[0]["config"]["model"] == "fake-model"


def test_load_history_returns_empty_for_missing_directory(tmp_path) -> None:
    assert load_experiment_history(tmp_path / "missing") == []


def test_run_experiment_validates_inputs() -> None:
    with pytest.raises(ValueError, match="name"):
        run_experiment("", object(), [EvaluationCase("q", {"a": 1})])
    with pytest.raises(ValueError, match="unique"):
        run_experiment(
            "bad-ks",
            object(),
            [EvaluationCase("q", {"a": 1})],
            ks=(1, 1),
        )



def test_diagnose_experiment_identifies_wrong_passage_and_duplicate_dominance():
    chunks = [
        Chunk(
            id="wrong-a", document_id="a", text="intro",
            metadata={"source": "a.md"}, start_char=0, end_char=5,
        ),
        Chunk(
            id="wrong-a-2", document_id="a", text="more intro",
            metadata={"source": "a.md"}, start_char=6, end_char=16,
        ),
        Chunk(
            id="evidence-a", document_id="a", text="answer evidence",
            metadata={"source": "a.md"}, start_char=20, end_char=35,
        ),
        Chunk(
            id="wrong-a-3", document_id="a", text="still intro",
            metadata={"source": "a.md"}, start_char=17, end_char=28,
        ),
        make_chunk("other", "other.md"),
    ]
    retriever = FakeRetriever(
        chunks, ["wrong-a", "wrong-a-2", "wrong-a-3", "other"]
    )
    cases = [EvaluationCase("find evidence", {"evidence-a": 3})]
    result = run_experiment("diagnostic-test", retriever, cases, ks=(1, 4))
    diagnosed = diagnose_experiment(
        result,
        [SourceEvaluationCase("find evidence", {"a.md": 3})],
        [
            PassageEvaluationCase(
                "find evidence",
                (PassageJudgment("answer", "a.md", 20, 35, 3),),
            )
        ],
    )

    query = diagnosed.query_results[0]
    assert "right_source_wrong_passage" in query.failure_categories
    assert "repeated_source_dominance" in query.failure_categories
    assert diagnosed.metrics["diagnostic_right_source_wrong_passage_rate"] == 1.0
    assert query.diagnostic_notes


def test_diagnose_experiment_identifies_low_ranked_evidence():
    chunks = [
        make_chunk("other", "other.md"),
        Chunk(
            id="evidence", document_id="a", text="evidence",
            metadata={"source": "a.md"}, start_char=10, end_char=18,
        ),
    ]
    result = run_experiment(
        "low-rank", FakeRetriever(chunks, ["other", "evidence"]),
        [EvaluationCase("q", {"evidence": 3})], ks=(1, 2),
    )
    diagnosed = diagnose_experiment(
        result,
        [SourceEvaluationCase("q", {"a.md": 3})],
        [PassageEvaluationCase("q", (PassageJudgment("p", "a.md", 10, 18, 3),))],
    )

    assert "relevant_passage_ranked_low" in diagnosed.query_results[0].failure_categories


def test_diagnose_experiment_identifies_missing_relevant_source():
    chunks = [make_chunk("other", "other.md")]
    result = run_experiment(
        "missing-source", FakeRetriever(chunks, ["other"]),
        [EvaluationCase("q", {"missing": 3})], ks=(1,),
    )
    diagnosed = diagnose_experiment(
        result,
        [SourceEvaluationCase("q", {"wanted.md": 3})],
        [PassageEvaluationCase("q", (PassageJudgment("p", "wanted.md", 0, 2, 3),))],
    )

    assert diagnosed.query_results[0].failure_categories == (
        "relevant_source_not_retrieved",
    )



def test_diagnose_experiment_detects_exact_duplicate_chunk_content():
    first = Chunk(
        id="first", document_id="a", text="Repeated evidence text",
        metadata={"source": "a.md"}, start_char=0, end_char=22,
    )
    second = Chunk(
        id="second", document_id="a", text="  Repeated   evidence text ",
        metadata={"source": "a.md"}, start_char=30, end_char=57,
    )
    result = run_experiment(
        "duplicate-content",
        FakeRetriever([first, second], ["first", "second"]),
        [EvaluationCase("q", {"first": 1})],
        ks=(1, 2),
    )
    diagnosed = diagnose_experiment(
        result,
        [SourceEvaluationCase("q", {"a.md": 1})],
        [
            PassageEvaluationCase(
                "q", (PassageJudgment("p", "a.md", 100, 110, 1),)
            )
        ],
    )

    assert "exact_duplicate_chunk_content" in diagnosed.query_results[0].failure_categories



def test_repeated_experiment_saves_runs_and_summarizes_metrics(tmp_path):
    chunks = [make_chunk("a", "a.md")]
    retriever = FakeRetriever(chunks, ["a"])
    result = run_repeated_experiment(
        "repeat-test",
        retriever,
        [EvaluationCase("q", {"a": 1})],
        tmp_path,
        repetitions=3,
        warmup_runs=1,
        ks=(1,),
        seed=42,
    )

    assert result["repetitions"] == 3
    assert len(result["run_ids"]) == 3
    assert result["summary"]["recall@1"]["mean"] == 1.0
    assert result["summary"]["recall@1"]["stddev"] == 0.0
    assert result["query_latency_ms"]["p95"] >= 0
    records = load_experiment_history(tmp_path)
    assert len(records) == 3
    assert {record["metadata"]["run_group_id"] for record in records} == {
        result["run_group_id"]
    }
    assert {record["metadata"]["repetition_index"] for record in records} == {1, 2, 3}
    assert all(record["metadata"]["seed"] == 42 for record in records)
    assert "python" in records[0]["metadata"]["environment"]


@pytest.mark.parametrize(
    ("repetitions", "warmup_runs"),
    [(0, 1), (11, 1), (1, -1), (1, 4)],
)
def test_repeated_experiment_rejects_invalid_counts(
    tmp_path, repetitions, warmup_runs
):
    with pytest.raises(ValueError):
        run_repeated_experiment(
            "invalid",
            object(),
            [EvaluationCase("q", {"a": 1})],
            tmp_path,
            repetitions=repetitions,
            warmup_runs=warmup_runs,
        )
