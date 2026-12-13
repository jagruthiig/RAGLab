# Retrieval reranking

A reranker takes a query and a shortlist of candidate passages, then scores how relevant each passage is to that query. A cross-encoder reads the query and passage together, allowing token-level interactions that a bi-encoder retrieval stage does not perform at search time.

A common architecture retrieves a larger candidate pool first and reranks that pool before returning the final top results. This adds inference cost and latency, so the candidate count and reranker should be evaluated against the quality improvement.

A reranker cannot recover evidence that the first-stage retriever did not retrieve. Candidate recall therefore places an upper bound on what the reranking stage can return.
