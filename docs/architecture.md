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
VectorIndex (cosine similarity)
      |
      v
Ranked chunks for a query
~~~

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. The embedder turns each chunk into a vector. The vector index compares a query vector with stored chunk vectors and returns the closest matches.

## What is not built yet

The current index is in memory, so its contents disappear when the Python process ends. Search also checks every vector, which is fine for a small collection but won't scale to a large one.

The next steps are to make retrieval easier to use, compare it with keyword search, and later connect retrieved passages to an answer generator.
