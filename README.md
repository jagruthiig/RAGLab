# RAGLab

I'm building RAGLab to understand how a Retrieval-Augmented Generation (RAG) system works under the hood. The aim is to build a document question-answering system, then test different ways of finding useful information from documents.

I'm starting with the basics instead of relying on a large RAG framework. That means writing and testing the smaller pieces first.

## What works right now

- Load UTF-8 `.txt` and `.md` files.
- Normalize line endings and keep the original paragraph breaks.
- Give each document a repeatable ID and store its source path.
- Split documents into character-based chunks with optional overlap.
- Keep each chunk linked to its original document, including its source and character positions.

PDF support, embeddings, search, and answer generation are not implemented yet.

## How the current code fits together

~~~text
Text / Markdown files
        |
        v
  load_directory()
        |
        v
     Document
        |
        v
  chunk_document()
        |
        v
      Chunks
  (text + source + offsets)
~~~

The next part of the project is to turn these chunks into searchable representations and retrieve relevant ones for a question.

## Run it locally

Requires Python 3.10 or newer.

~~~bash
git clone https://github.com/jagruthiig/RAGLab.git
cd RAGLab

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
pytest
~~~

## Try the ingestion and chunking code

Put a `.txt` or `.md` file inside `data/raw/`, then run:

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

## Project notes

The implementation notes are in the [docs](docs/) folder. Tests live in [tests](tests/).

A few choices I'm keeping simple for now:

- Chunk sizes are measured in characters, not tokens.
- Chunking uses a sliding window; it doesn't preserve sentence boundaries yet.
- The loaders support plain text and Markdown only.
- I'm adding features in small steps and testing each part before building on it.
