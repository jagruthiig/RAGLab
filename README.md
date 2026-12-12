# RAGLab

I'm building RAGLab to understand how a Retrieval-Augmented Generation (RAG) system works under the hood. The aim is to build a document question-answering system, then test different ways of finding useful information from documents.

I'm starting with the basics instead of relying on a large RAG framework. That means writing and testing the smaller pieces first.

## What works right now

- Load UTF-8 .txt and .md files.
- Normalize line endings and keep the original paragraph breaks.
- Give each document a repeatable ID and store its source path.
- Split documents into character-based chunks with optional overlap.
- Create local text embeddings using Sentence Transformers (optional dependency).
- Search an in-memory vector index using cosine similarity.
- Keep each result linked to its original document and source.

PDF support, persistent vector storage, and answer generation are not implemented yet.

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
        |
        v
      Embed
        |
        v
   VectorIndex
        |
        v
 Similar chunks for a query
~~~

The index currently lives in memory and checks every stored vector. It is a simple baseline, not a solution for a very large collection.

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

To use the real local embedding model, install the optional dependency too:

~~~bash
pip install -e ".[dev,embeddings]"
~~~

## Try it

Put a .txt or .md file inside data/raw/, then run:

~~~python
from raglab.documents import load_directory
from raglab.chunking import chunk_document
from raglab.embedding import SentenceTransformerEmbedder
from raglab.vector_store import VectorIndex

documents = load_directory("data/raw")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(document)
]

embedder = SentenceTransformerEmbedder()
vectors = embedder.embed([chunk.text for chunk in chunks])

index = VectorIndex()
index.add(chunks, vectors)

question = "What does the document explain?"
query_vector = embedder.embed([question])[0]

for result in index.search(query_vector, top_k=3):
    print(result.score, result.chunk.metadata["source"])
    print(result.chunk.text)
~~~

## Project notes

The implementation notes are in the docs/ folder. Tests live in tests/.

A few choices I'm keeping simple for now:

- Chunk sizes are measured in characters, not tokens.
- The first index uses exact cosine similarity and stores vectors in memory.
- The loaders support plain text and Markdown only.
- I'm adding features in small steps and testing each part before building on it.
