# Chunking — First Implementation

## What chunking does

Chunking splits a normalized `Document` into smaller passages that can be indexed and retrieved independently. Each `Chunk` retains its parent document ID, source metadata, and character offsets so retrieved evidence can be traced back to its source.

## Current strategy: fixed-size character windows

RAGLab's first strategy uses a sliding window over Python string characters:

- `chunk_size` is the maximum number of characters in a chunk.
- `chunk_overlap` is the number of trailing characters repeated at the beginning of the next chunk.
- The step between chunk starts is `chunk_size - chunk_overlap`.
- The final chunk can be shorter than the configured size.

For example, with text `abcdefghij`, chunk size 4, and overlap 2:

| Chunk | Text | Character range |
|---|---|---|
| 1 | `abcd` | [0, 4) |
| 2 | `cdef` | [2, 6) |
| 3 | `efgh` | [4, 8) |
| 4 | `ghij` | [6, 10) |

Ranges are zero-based and end-exclusive, matching Python slicing.

## Why overlap?

A relevant sentence or fact can fall across a chunk boundary. Overlap gives the next chunk some of the preceding context, reducing the chance that a boundary splits useful information into disconnected pieces.

Overlap is not free: it creates duplicate text in the index, increases storage, and can return near-duplicate results. Its value must be evaluated rather than assumed.

## Traceability and IDs

Every chunk stores:

- `document_id`: the parent document's ID
- `metadata`: a copy of the document's source metadata
- `start_char` and `end_char`: its position in the normalized document text
- `id`: a deterministic SHA-256-derived identifier based on the parent ID, offsets, and chunk text

This information will later support source citations, deduplication, and error analysis.

## Current limitations

This implementation counts characters, not model tokens. Character counts do not correspond exactly to token counts: different words, punctuation, languages, and tokenizers produce different token lengths. The strategy also does not try to preserve sentence or paragraph boundaries.

These are deliberate limitations for the first baseline. Later experiments can compare token-aware and structure-aware chunking using the same evaluation questions and retrieval metrics.

## Usage

```python
from raglab.chunking import chunk_document
from raglab.documents import load_directory

documents = load_directory("data/raw")

for document in documents:
    chunks = chunk_document(document, chunk_size=500, chunk_overlap=50)
    for chunk in chunks:
        print(chunk.id, chunk.metadata["source"])
        print(chunk.start_char, chunk.end_char, chunk.text)
```
