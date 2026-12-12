# How RAGLab is put together

The goal is to build a RAG system one piece at a time, so each part can be understood and tested on its own.

## Current pipeline

~~~text
.txt / .md files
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
Chunk objects
      |
      v
Sentence Transformers
      |
      v
DenseRetriever
      |
      v
Ranked chunks for a query
~~~

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. The embedder turns each chunk into a vector. The dense retriever embeds a question with the same model and asks the vector index to return the closest chunks.

## What is not built yet

The current index is in memory, so its contents disappear when the Python process ends. Search also checks every vector, which is fine for a small collection but won't scale to a large one.

Keyword search, reranking, persistent storage, and answer generation are not implemented yet. The next step is to add a keyword-based baseline so we can compare lexical and semantic retrieval on the same documents.
