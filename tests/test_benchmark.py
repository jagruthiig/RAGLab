"""Tests for benchmark loading and comparison."""

import json
from pathlib import Path

import pytest

from raglab.benchmark import (
    compare_retrievers,
    format_comparison,
    load_benchmark_cases,
    load_passage_benchmark_cases,
    load_source_benchmark_cases,
    validate_benchmark_dataset,
)
from raglab.chunking import Chunk
from raglab.documents import Document, load_directory
from raglab.evaluation import (
    EvaluationCase,
    PassageEvaluationCase,
    PassageJudgment,
    SourceEvaluationCase,
)
from raglab.vector_store import SearchResult


def make_chunk(chunk_id: str, source: str) -> Chunk:
    text = f"Text from {source}"
    return Chunk(
        id=chunk_id,
        document_id=f"doc-{source}",
        text=text,
        metadata={"source": source},
        start_char=0,
        end_char=len(text),
    )


class FakeRetriever:
    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.chunks = []

    def add_chunks(self, chunks) -> None:
        self.chunks.extend(chunks)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        by_id = {chunk.id: chunk for chunk in self.chunks}
        return [
            SearchResult(chunk=by_id[chunk_id], score=1.0)
            for chunk_id in self.ranking[:top_k]
            if chunk_id in by_id
        ]


def test_load_benchmark_cases_maps_sources_to_chunk_ids(tmp_path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "query": "find alpha",
                        "relevant_sources": {"alpha.md": 3, "beta.md": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    chunks = [make_chunk("a1", "alpha.md"), make_chunk("b1", "beta.md")]

    cases = load_benchmark_cases(path, chunks)

    assert cases == [EvaluationCase("find alpha", {"a1": 3, "b1": 1})]


def test_load_benchmark_rejects_unknown_source(tmp_path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {"cases": [{"query": "q", "relevant_sources": {"missing.md": 1}}]}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown relevant source"):
        load_benchmark_cases(path, [make_chunk("a", "known.md")])


def test_compare_retrievers_indexes_same_chunks_and_returns_metrics() -> None:
    chunks = [make_chunk("a", "a.md"), make_chunk("b", "b.md")]
    cases = [EvaluationCase("q", {"a": 1})]
    retrievers = {
        "first": FakeRetriever(["a", "b"]),
        "second": FakeRetriever(["b", "a"]),
    }

    results = compare_retrievers(retrievers, chunks, cases, ks=(1, 2))

    assert results["first"]["recall@1"] == 1.0
    assert results["second"]["recall@1"] == 0.0
    assert all(len(retriever.chunks) == 2 for retriever in retrievers.values())


def test_format_comparison_returns_readable_table() -> None:
    rendered = format_comparison(
        {
            "dense": {"recall@1": 0.5, "mrr": 0.75},
            "bm25": {"recall@1": 1.0, "mrr": 1.0},
        }
    )

    assert "Retriever" in rendered
    assert "recall@1" in rendered
    assert "bm25" in rendered
    assert "1.000" in rendered


def test_compare_requires_at_least_one_retriever() -> None:
    with pytest.raises(ValueError, match="retrievers"):
        compare_retrievers({}, [], [EvaluationCase("q", {"a": 1})])



def test_load_source_benchmark_cases_preserves_source_grades(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({
            "cases": [{
                "query": "find alpha",
                "relevant_sources": {"alpha.md": 3, "beta.md": 1},
            }]
        }),
        encoding="utf-8",
    )

    cases = load_source_benchmark_cases(path)

    assert cases == [
        SourceEvaluationCase("find alpha", {"alpha.md": 3, "beta.md": 1})
    ]



def test_load_passage_cases_resolves_exact_text_to_document_offsets(tmp_path):
    passage_text = "The answer-bearing sentence is here."
    document = Document(
        id="doc-a",
        text=f"Intro. {passage_text} Outro.",
        metadata={"source": "alpha.md", "file_type": ".md"},
    )
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({
            "cases": [{
                "query": "find answer",
                "relevant_passages": [{
                    "id": "answer",
                    "source": "alpha.md",
                    "text": passage_text,
                    "grade": 3,
                }],
            }]
        }),
        encoding="utf-8",
    )

    cases = load_passage_benchmark_cases(path, [document])

    start = document.text.index(passage_text)
    assert cases == [
        PassageEvaluationCase(
            "find answer",
            (PassageJudgment("answer", "alpha.md", start, start + len(passage_text), 3),),
        )
    ]


def test_load_passage_cases_rejects_text_not_found(tmp_path):
    document = Document(
        id="doc-a", text="Some source text.", metadata={"source": "alpha.md"}
    )
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({
            "cases": [{
                "query": "q",
                "relevant_passages": [{
                    "id": "missing", "source": "alpha.md",
                    "text": "not in source", "grade": 1,
                }],
            }]
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not found"):
        load_passage_benchmark_cases(path, [document])


def test_split_aware_loader_selects_only_requested_split(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({
            "cases": [
                {
                    "query": "development query",
                    "split": "development",
                    "relevant_sources": {"alpha.md": 2},
                },
                {
                    "query": "test query",
                    "split": "test",
                    "relevant_sources": {"beta.md": 1},
                },
            ]
        }),
        encoding="utf-8",
    )
    chunks = [
        make_chunk("a", "alpha.md"),
        make_chunk("b", "beta.md"),
    ]

    cases = load_benchmark_cases(path, chunks, split="development")

    assert [case.query for case in cases] == ["development query"]
    with pytest.raises(ValueError, match="no cases"):
        load_benchmark_cases(path, chunks, split="train")


def test_split_loader_rejects_unknown_split(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="split must be one of"):
        load_source_benchmark_cases(path, split="validation")


def test_validate_benchmark_dataset_checks_metadata_and_evidence(tmp_path):
    document = Document(
        id="doc-a",
        text="The evidence sentence is unique.",
        metadata={"source": "alpha.md"},
    )
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({
            "version": "1.0",
            "cases": [{
                "id": "case-1",
                "query": "find the evidence",
                "split": "development",
                "difficulty": "easy",
                "query_type": "lexical",
                "relevant_sources": {"alpha.md": 3},
                "relevant_passages": [{
                    "id": "passage-1",
                    "source": "alpha.md",
                    "text": "The evidence sentence is unique.",
                    "grade": 3,
                }],
            }],
        }),
        encoding="utf-8",
    )

    report = validate_benchmark_dataset(path, [document])

    assert report["case_count"] == 1
    assert report["split_counts"] == {
        "development": 1, "test": 0, "train": 0,
    }
    assert report["passage_judgment_count"] == 1
    assert report["has_held_out_test_split"] is False


def test_validate_benchmark_dataset_rejects_duplicate_case_ids(tmp_path):
    document = Document(
        id="doc-a",
        text="Evidence.",
        metadata={"source": "alpha.md"},
    )
    case = {
        "id": "duplicate",
        "query": "q",
        "split": "development",
        "difficulty": "easy",
        "query_type": "lexical",
        "relevant_sources": {"alpha.md": 1},
        "relevant_passages": [{
            "id": "p", "source": "alpha.md", "text": "Evidence.", "grade": 1,
        }],
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate benchmark case id"):
        validate_benchmark_dataset(path, [document])


def test_repository_benchmark_dataset_passes_validation():
    root = Path(__file__).resolve().parents[1]
    documents = load_directory(root / "data" / "benchmark" / "documents")

    report = validate_benchmark_dataset(
        root / "data" / "benchmark" / "cases.json",
        documents,
    )

    assert len(documents) == 8
    assert report["case_count"] == 13
    assert report["passage_judgment_count"] == 14
    assert report["split_counts"]["development"] == 13
    assert report["has_held_out_test_split"] is False
