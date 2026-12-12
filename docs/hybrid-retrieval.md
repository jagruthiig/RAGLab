# Hybrid retrieval

RAGLab has two retrieval methods with different strengths:

- Dense retrieval compares embedding vectors, so it can find related meanings even when wording differs.
- BM25 ranks chunks by matching query terms, which helps with names, identifiers, and exact technical phrases.

Hybrid retrieval combines their ranked lists. It does not add their raw scores because cosine similarity and BM25 scores use different scales.

## Reciprocal rank fusion

RAGLab uses reciprocal rank fusion (RRF). For a chunk d, its fused score is:

$$
\\operatorname{RRF}(d) = \\sum_{r \\in R(d)} \\frac{1}{k + \\operatorname{rank}_r(d)}
$$

Here, R(d) is the set of retrieval rankings that contain the chunk, rank starts at 1, and k is a positive constant (60 by default). A chunk found near the top by both methods receives contributions from both lists.

The score represents agreement between rankings. It is not a probability or a relevance score on the same scale as cosine similarity or BM25.

## Usage

Create the dense and keyword retrievers, then pass both to HybridRetriever:

~~~python
from raglab.bm25 import BM25Retriever
from raglab.embedding import SentenceTransformerEmbedder
from raglab.hybrid import HybridRetriever
from raglab.retrieval import DenseRetriever

dense = DenseRetriever(SentenceTransformerEmbedder())
keyword = BM25Retriever()
retriever = HybridRetriever(dense, keyword)

retriever.add_chunks(chunks)
results = retriever.retrieve("How does BERT calculate attention?", top_k=5)
~~~

The same chunks are added to both indexes. At query time, both retrievers return ranked results and RRF combines them, removing duplicate chunk IDs.

## Current limits

Both indexes are in memory. The implementation asks each retriever for top_k candidates, so the fused list can contain fewer than top_k unique chunks. The next evaluation step should compare dense, BM25, and hybrid retrieval on the same query set rather than assuming hybrid is always better.
