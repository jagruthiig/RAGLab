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
        CrossEncoderReranker (optional)
                    |
                    v
              Ranked chunks
                    |
                    v
               RAGPipeline
                    |
                    v
          Grounded text generation
                    |
                    v
        Answer + structured sources
                    |
                    v
             Evaluation metrics
                    |
                    v
          Experiment JSON records
```

The loader reads text and Markdown files and records where each document came from. The chunker splits documents into smaller pieces. Dense retrieval embeds chunks and questions, then compares vectors. BM25 tokenizes chunks and ranks them using term frequency, inverse document frequency, and document length. Hybrid retrieval combines the two ranked lists with reciprocal rank fusion (RRF).

The optional cross-encoder reranker receives the query and candidate chunk text together. It scores each pair and reorders the candidate list. It cannot recover evidence that the first-stage retriever did not return.

## Answer generation

RAGPipeline passes the question to a retriever, labels the returned chunks, and builds a prompt that tells the language model to answer only from that evidence. The response includes the generated answer and a structured list of the exact source chunks supplied to the model. Inline labels such as [S1] are checked against the labels assigned to retrieved chunks. The answer evaluator reports label precision and sentence-level citation coverage. These are structural checks only; they do not establish that a cited passage entails the nearby claim.

The OpenAI chat adapter is optional. The core pipeline uses a TextGenerator interface, so it can be tested with a fake generator or connected to another provider without changing retrieval.

## Evaluation and experiments

The retrieval evaluator calculates Recall@K, MRR, and nDCG@K from query cases with known relevant chunk IDs. Answer evaluation adds citation checks, token-overlap comparison against reference answers, and claim-level assessments supplied by human reviewers. The fixed example benchmark compares dense, BM25, hybrid, and hybrid-plus-reranking on the same queries and relevance labels.

The experiment runner saves aggregate metrics, per-query latency, ranked chunks, and missed relevant chunk IDs as JSON under reports/experiments/. The output directory is ignored by Git.

## Current limits

The uploaded source files are stored locally (by default in `data/uploads/`). When the API starts with a pipeline configured, it reloads those files and rebuilds the retrieval index. The index itself is in memory; RAGLab does not currently use a persistent vector database. Dense search checks every stored vector, which is a useful baseline for inspecting the implementation but will not scale to a large collection.

The Streamlit dashboard is the user interface for uploading documents, asking questions, and inspecting retrieval experiments and traces. Experiment reports and query traces are written to local JSON files. These are local persistence mechanisms, not a shared database or distributed storage layer.

The benchmark is deliberately small and is a smoke test for the experiment pipeline, not evidence that one retrieval method is generally better. Latency measurements are local observations, not controlled performance results. RAGLab does not run an automatic semantic faithfulness judge. The claim-support score uses assessments supplied by a human reviewer or an external evaluator; it does not infer support by itself.
