# RAGLab Architecture — Initial Design

## 1. Design objective

RAGLab separates the stages of a retrieval-augmented generation pipeline so that each stage can be implemented, tested, measured, and replaced independently.

The initial architecture is intentionally small. Interfaces will be introduced when there are concrete implementations to compare, rather than creating abstractions without a use case.

## 2. Core pipeline

1. **Ingestion:** read source files and extract text plus source metadata.
2. **Normalization:** convert extracted content into a consistent document representation.
3. **Chunking:** split documents into retrievable passages while retaining source references.
4. **Indexing:** create representations needed by dense and lexical retrieval.
5. **Retrieval:** return candidate passages for a user query.
6. **Reranking:** optionally reorder candidates using a more expensive relevance model.
7. **Context building:** select and format evidence for the language model.
8. **Generation:** produce an answer grounded in the selected evidence.
9. **Evaluation:** measure retrieval, answer, citation, and runtime behavior.

## 3. Engineering lab

The engineering lab will run controlled experiments. An experiment should record at least:

- Dataset and corpus version
- Chunking configuration
- Retrieval method and its parameters
- Reranker configuration, if used
- Evaluation metrics
- Runtime measurements
- Software/model versions where applicable

Comparisons are meaningful only when the compared systems use the same evaluation questions and compatible evaluation conditions.

## 4. Evaluation dimensions

### Retrieval quality

- **Recall@K:** whether relevant evidence appears among the first K retrieved results.
- **MRR:** how highly the first relevant result is ranked.
- **nDCG:** ranking quality that can account for graded relevance.

### Answer and evidence quality

- **Faithfulness:** whether generated claims are supported by retrieved context.
- **Citation correctness:** whether cited sources actually support the associated claims.

### Runtime

- **Latency:** elapsed time for defined pipeline stages and end-to-end requests.

Metric definitions, relevance-label formats, and aggregation rules will be documented alongside their implementations.

## 5. Current implementation

The first milestone contains:

- A Python package scaffold
- A validated settings object for chunk size, overlap, and retrieval top-k
- Automated tests for valid and invalid settings

No document ingestion, retrieval, vector database, or generation code exists yet. Those will be added and tested in later milestones.
