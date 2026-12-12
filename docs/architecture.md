# How RAGLab is put together

RAGLab builds a retrieval pipeline from smaller components so each stage can be tested and compared.

## Current pipeline

```text
.txt / .md files
      |
      v
load_directory()
      |
      v
Document objects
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
             Candidate chunks
                    |
                    v
        CrossEncoderReranker (optional)
                    |
                    v
             Ranked results
                    |
                    v
             Evaluation metrics
                    |
                    v
          Experiment JSON records
```

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. Dense retrieval embeds chunks and questions, then compares vectors. BM25 tokenizes chunks and ranks them using term frequency, inverse document frequency, and document length. Hybrid retrieval combines the two ranked lists with reciprocal rank fusion (RRF).

The optional cross-encoder reranker receives the query and candidate chunk text together. It scores each pair and reorders the candidate list. It does not search the full corpus, so it cannot recover evidence that the first-stage retriever did not return.

## Evaluation and experiments

The evaluation module calculates Recall@K, MRR, and nDCG@K from query cases with known relevant chunk IDs. The fixed example benchmark under data/benchmark/ compares dense, BM25, hybrid, and hybrid-plus-reranking on the same queries and relevance labels.

The experiment runner saves aggregate metrics, per-query latency, ranked chunks, and missed relevant chunk IDs as JSON under reports/experiments/. The output directory is ignored by Git.

## Current limits

The indexes are in memory, so their contents disappear when the Python process ends. Dense search checks every stored vector, which is useful as a transparent baseline but will not scale to a large collection.

The benchmark is deliberately small and is a smoke test for the experiment pipeline, not evidence that one retrieval method is generally better. Latency measurements are local observations, not controlled performance results. Persistent storage, answer generation, and a dashboard are not implemented yet.
