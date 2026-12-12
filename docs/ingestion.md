# Document Ingestion — Milestone 1

## Goal

Convert source files into a consistent representation that later pipeline stages can consume without needing to know how the original file was stored.

## Document model

A `Document` contains:

- `id`: a deterministic 16-character identifier derived from the source label and normalized text.
- `text`: extracted text with normalized line endings and trimmed document boundaries.
- `metadata`: source information, including the source label and file type.

The source metadata is essential for traceability. Later, when a chunk is retrieved, the application must be able to identify the document it came from and provide a useful citation.

## Supported input formats

The first implementation supports UTF-8 plain text (`.txt`) and Markdown (`.md`). PDF and other formats are deliberately deferred until the basic ingestion contract is tested.

## Directory behavior

`load_directory` searches recursively and processes matching files in sorted path order. Unsupported extensions are ignored. A supported file that cannot be decoded or contains no usable text raises an error; it is not silently discarded.

For directory ingestion, source labels are relative paths. This makes document IDs stable across different absolute checkout locations when the relative path and content remain unchanged.

## Why deterministic IDs?

A deterministic ID helps identify the same source content across repeated ingestion runs. The current ID is based on both source label and normalized content:

`SHA256(source + separator + normalized_text)`

This is a practical first version, not a universal identity scheme. If the content or source path changes, the ID changes. Later stages may need separate document and chunk identifiers.

## Scope and limitations

- Text extraction is not yet implemented for PDF, DOCX, HTML, or scanned documents.
- UTF-8 is the required encoding.
- Normalization is intentionally conservative: line endings are standardized and outer whitespace is removed, while internal paragraph and line boundaries are preserved.
- The loader does not yet persist documents to a database or index.
