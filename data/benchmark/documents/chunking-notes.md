# Document chunking

Chunking divides a long document into smaller passages before embedding and retrieval. The goal is to keep each passage focused while preserving enough surrounding context to make it understandable.

A fixed-size chunker uses a target length and may overlap adjacent chunks. Overlap can preserve information near boundaries, but too much overlap creates redundant results and increases indexing cost.

Chunk boundaries should respect document structure when possible. Splitting at paragraph or section boundaries can preserve meaning better than cutting text at arbitrary character positions, although structured splitting needs more logic.

The right chunk size depends on the documents, questions, embedding model, and context budget. It should be measured with a representative retrieval benchmark rather than chosen from a universal rule.
