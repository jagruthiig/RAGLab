"""Tests for document representation and text ingestion."""

from pathlib import Path

import pytest

from raglab.documents import Document, load_directory, load_text_file


def test_load_text_file_normalizes_line_endings_and_metadata(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_bytes(b"  First line.\r\nSecond line.\r\n")

    document = load_text_file(source)

    assert document.text == "First line.\nSecond line."
    assert document.metadata["source"] == source.as_posix()
    assert document.metadata["file_type"] == "txt"
    assert len(document.id) == 16


def test_same_source_and_content_produce_same_id(tmp_path: Path) -> None:
    source = tmp_path / "repeat.md"
    source.write_text("# RAGLab\nA document.", encoding="utf-8")

    first = load_text_file(source)
    second = load_text_file(source)

    assert first.id == second.id


def test_different_sources_produce_different_ids(tmp_path: Path) -> None:
    first_path = tmp_path / "one.txt"
    second_path = tmp_path / "two.txt"
    first_path.write_text("Same content", encoding="utf-8")
    second_path.write_text("Same content", encoding="utf-8")

    assert load_text_file(first_path).id != load_text_file(second_path).id


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "notes.pdf"
    source.write_text("Not supported yet", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_text_file(source)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("  \n  ", encoding="utf-8")

    with pytest.raises(ValueError, match="no usable text"):
        load_text_file(source)


def test_directory_load_is_recursive_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "z.txt").write_text("Z document", encoding="utf-8")
    nested = tmp_path / "chapter"
    nested.mkdir()
    (nested / "a.md").write_text("# A document", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("ignore me", encoding="utf-8")

    documents = load_directory(tmp_path)

    assert [document.metadata["source"] for document in documents] == [
        "chapter/a.md",
        "z.txt",
    ]


def test_directory_can_filter_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Text", encoding="utf-8")
    (tmp_path / "b.md").write_text("Markdown", encoding="utf-8")

    documents = load_directory(tmp_path, extensions={"md"})

    assert len(documents) == 1
    assert documents[0].metadata["file_type"] == "md"


def test_document_requires_source_metadata() -> None:
    with pytest.raises(ValueError, match="source"):
        Document(id="abc", text="Some text", metadata={})


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "missing")
