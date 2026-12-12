# Splitting documents into chunks

Search works better when it can return a relevant passage instead of an entire long document. RAGLab's first chunker uses a simple sliding window over the document text.

## Chunk size and overlap

- `chunk_size` is the maximum number of characters in one chunk.
- `chunk_overlap` is how many characters are repeated in the next chunk.
- The next chunk starts at `chunk_size - chunk_overlap` characters after the previous start.

For example, with `abcdefghij`, a chunk size of 4, and overlap of 2:

| Chunk | Text | Character range |
|---|---|---|
| 1 | `abcd` | [0, 4) |
| 2 | `cdef` | [2, 6) |
| 3 | `efgh` | [4, 8) |
| 4 | `ghij` | [6, 10) |

The ranges start at zero and the end position is not included, just like Python string slices.

## Why repeat some text?

A sentence or useful detail might sit right at a chunk boundary. Repeating a little text gives the next chunk some context. Too much overlap, though, means more stored text and more similar results during search. We'll need to measure the trade-off later.

## What a chunk keeps

Each `Chunk` stores its own ID, the parent document ID, the text, a copy of the source metadata, and its start and end character positions. This lets us trace a retrieved passage back to the original file.

## Current limitations

This version counts Python characters, not model tokens. It also cuts at fixed positions, so it can split a sentence. That's fine for a first baseline; later we can compare it with token-based or sentence-aware approaches.

## Example

~~~python
from raglab.documents import load_directory
from raglab.chunking import chunk_document

documents = load_directory("data/raw")

for document in documents:
    chunks = chunk_document(document, chunk_size=500, chunk_overlap=50)
    for chunk in chunks:
        print(chunk.metadata["source"], chunk.start_char, chunk.end_char)
        print(chunk.text)
~~~


When `chunk_overlap` is omitted, the function uses up to 50 characters of overlap, capped at `chunk_size - 1`. This keeps small custom chunk sizes usable without silently accepting an explicitly invalid overlap. Pass `chunk_overlap=0` for non-overlapping chunks.
