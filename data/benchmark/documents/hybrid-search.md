# Hybrid search

Hybrid retrieval combines dense semantic search with keyword search such as BM25. Dense search uses cosine similarity between embedding vectors, while BM25 produces a term-based relevance score. Their raw scores have different scales, so adding them directly is not a sound default. Reciprocal Rank Fusion combines the rank positions from both result lists instead of comparing their raw scores.
