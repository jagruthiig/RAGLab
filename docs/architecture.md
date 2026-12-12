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
      +-------------+-------------+
                    |
                    v
              HybridRetriever
          (reciprocal rank fusion)
                    |
                    v
              Ranked candidates
                    |
                    v
          Cross-encoder reranking
                    |
                    v
             Evaluation metrics
~~~

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. Dense retrieval embeds chunks and questions, then compares vectors. BM25 tokenizes chunks and ranks them using term frequency, inverse document frequency, and document length. Hybrid retrieval combines the two ranked lists with reciprocal rank fusion (RRF), avoiding direct comparison of their differently scaled raw scores.

## What is not built yet

The current indexes are in memory, so their contents disappear when the Python process ends. Dense search also checks every vector, which is fine for a small collection but will not scale to a large one.

Persistent storage and answer generation are not implemented yet. The optional cross-encoder reranker can reorder a candidate list from an existing retriever. The evaluation module calculates Recall@K, MRR, and nDCG@K from query cases with known relevant chunk IDs. A small fixed benchmark under data/benchmark/ and scripts/run_benchmark.py compare dense, BM25, and hybrid retrieval using the same queries and labels. This is a baseline runner; it does not yet save experiment history or timing.


The benchmark runner now records each retrieval run as JSON under reports/experiments/. Records include aggregate metrics, per-query latency, ranked evidence, and missed relevant chunk IDs. This makes it possible to inspect failure cases instead of looking only at averages. Local reports are ignored by Git.
