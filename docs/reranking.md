# Cross-encoder reranking

RAGLab now has an optional second-stage reranker. The first-stage retriever finds a candidate pool quickly. A cross-encoder then reads each query and candidate chunk together and assigns a relevance score. The candidates are sorted by those new scores.

## Why two stages?

A bi-encoder (our dense retriever) embeds documents and queries separately. Document vectors can be calculated once and reused, which makes retrieval practical over a larger collection.

A cross-encoder processes the query and a candidate passage together. It can model interactions between the words in both texts more directly, but it must run for every candidate. That is why it is normally applied to a smaller candidate pool rather than the entire corpus.

## Use it

```python
from raglab.embedding import SentenceTransformerEmbedder
from raglab.hybrid import HybridRetriever
from raglab.reranking import CrossEncoderReranker, RerankedRetriever
from raglab.retrieval import DenseRetriever
from raglab.bm25 import BM25Retriever

embedder = SentenceTransformerEmbedder()
hybrid = HybridRetriever(DenseRetriever(embedder), BM25Retriever())
retriever = RerankedRetriever(
    hybrid,
    CrossEncoderReranker(),
    candidate_k=20,
)
retriever.add_chunks(chunks)

results = retriever.retrieve("What does the document explain?", top_k=5)
```

The default cross-encoder is `cross-encoder/ms-marco-MiniLM-L-6-v2`. Sentence Transformers is an optional dependency; install it with `pip install -e ".[embeddings]"`. The first run may download the model.

## What candidate_k means

If the caller asks for five results and candidate_k is 20, the hybrid retriever first returns up to 20 candidates. The cross-encoder scores those candidates and returns the best five.

Reranking cannot recover a relevant chunk that never entered the candidate pool. Candidate recall therefore matters: choose a candidate depth that gives the reranker a reasonable chance of seeing the relevant evidence.

## Tradeoffs and limits

- Reranking adds model inference time after retrieval.
- The cross-encoder score is a ranking score, not a calibrated probability.
- The model was trained for general passage ranking; domain-specific data may behave differently.
- The current implementation is local and reranks one query at a time.
- This is a baseline integration, not a claim that reranking improves every benchmark.
