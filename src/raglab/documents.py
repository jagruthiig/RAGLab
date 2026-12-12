"""Document representation and lightweight text/Markdown ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

SUPPORTED_EXTENSIONS = {".txt", ".md"}


@dataclass(frozen=True, slots=True)
class Document:
    """A normalized text document with a stable identifier and source metadata."""

    id: str
    text: str
    metadata: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Document id cannot be empty")
        if not self.text.strip():
            raise ValueError("Document text cannot be empty")
        if "source" not in self.metadata:
            raise ValueError("Document metadata must include a 'source' field")


def _normalize_text(text: str) -> str:
    """Normalize line endings and remove whitespace at the document boundaries."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def load_text_file(path: str | Path, *, source: str | None = None) -> Document:
    """Load one UTF-8 .txt or .md file into a Document.

    Args:
        path: Path to the source file.
        source: Optional source label stored in metadata. Directory ingestion
            supplies a relative path so IDs do not depend on the machine's
            absolute checkout location.

    Raises:
        FileNotFoundError: If the source file does not exist.
        ValueError: If the extension is unsupported or the file has no text.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """
    file_path = Path(path)

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{file_path.suffix}'. Supported: {allowed}"
        )

    raw_text = file_path.read_text(encoding="utf-8")
    normalized_text = _normalize_text(raw_text)

    if not normalized_text:
        raise ValueError(f"File contains no usable text: {file_path}")

    source_label = source if source is not None else file_path.as_posix()
    digest_input = f"{source_label}\0{normalized_text}".encode("utf-8")
    document_id = hashlib.sha256(digest_input).hexdigest()[:16]

    return Document(
        id=document_id,
        text=normalized_text,
        metadata={
            "source": source_label,
            "file_type": file_path.suffix.lower().lstrip("."),
        },
    )


def load_directory(
    directory: str | Path,
    *,
    extensions: set[str] | None = None,
) -> list[Document]:
    """Load supported files recursively in deterministic path order.

    Files with extensions outside the selected set are ignored. Errors from
    supported files are raised rather than silently dropping source material.
    """
    root = Path(directory)

    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Expected a directory, received a file: {root}")

    selected_extensions = (
        {extension.lower() if extension.startswith(".") else f".{extension.lower()}"
         for extension in extensions}
        if extensions is not None
        else SUPPORTED_EXTENSIONS
    )

    documents: list[Document] = []
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in selected_extensions:
            relative_source = file_path.relative_to(root).as_posix()
            documents.append(load_text_file(file_path, source=relative_source))

    return documents
