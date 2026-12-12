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
      +---------------------------+
      |                           |
      v                           v
Sentence Transformers          Tokenizer
      |                           |
      v                           v
DenseRetriever                BM25Retriever
      |                           |
      v                           v
Dense results                Keyword results
~~~

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. Dense retrieval embeds chunks and questions, then compares vectors. BM25 tokenizes chunks and ranks them using term frequency, inverse document frequency, and document length.

## What is not built yet

The current index is in memory, so its contents disappear when the Python process ends. Search also checks every vector, which is fine for a small collection but won't scale to a large one.

Hybrid retrieval, reranking, persistent storage, and answer generation are not implemented yet. Dense and BM25 retrieval can now be run separately; the next step is to compare their results on the same questions.
