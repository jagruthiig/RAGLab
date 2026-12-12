# RAGLab — Retrieval Engineering & Evaluation Platform

RAGLab is an open-source learning and engineering platform for building, benchmarking, evaluating, and improving Retrieval-Augmented Generation (RAG) pipelines.

It is designed to answer two questions:

1. **Can a RAG application answer questions over a document collection with useful, traceable evidence?**
2. **How do we know which retrieval and pipeline configuration works best, and why?**

RAGLab is not a new RAG algorithm. It is a controlled environment for implementing and comparing established RAG techniques.

## Project goals

- Build a working document question-answering application.
- Implement retrieval methods as replaceable components.
- Run repeatable experiments over a fixed evaluation dataset.
- Measure retrieval quality, answer quality, citation quality, and latency.
- Inspect failure cases instead of relying on a single aggregate score.
- Document trade-offs so results are explainable and reproducible.

## Planned capabilities

| Area | Planned approaches / measurements |
|---|---|
| Ingestion | Text and Markdown loading, normalization, metadata; PDF planned |
| Chunking | Fixed-size, overlap, and structure-aware strategies |
| Retrieval | Dense, BM25, hybrid |
| Ranking | Optional cross-encoder reranking |
| Generation | Evidence-grounded answers with citations |
| Retrieval evaluation | Recall@K, MRR, nDCG |
| Answer evaluation | Faithfulness and citation correctness |
| Operations | Latency, experiment tracking, failure inspection |

These capabilities will be implemented incrementally. A metric or technique will only be marked complete once it has code and tests.

## Architecture

The system is organized around separable components:

```text
Documents
   |
   v
Ingestion -> Chunking -> Indexing
                         |       |
                         v       v
                    Dense Index  BM25 Index
                         |       |
                         +---+---+
                             v
                       Retrieval
                             |
                       (Reranking)
                             |
                             v
                       Context Builder
                             |
                             v
                       Answer Generator
                             |
                    Answer + Citations

Evaluation Dataset -> Retrieval Metrics / Answer Metrics / Latency
                                      |
                                      v
                              Experiment Reports
```

## Repository structure

```text
RAGLab/
├── docs/                  # Architecture and engineering notes
├── src/raglab/            # Installable Python package
│   ├── __init__.py
│   ├── config.py           # Validated project settings
│   └── documents.py        # Document model and text ingestion
├── tests/                 # Automated tests
├── data/
│   ├── raw/                # Input documents (not committed)
│   └── processed/          # Derived data (not committed)
├── .gitignore
├── pyproject.toml         # Build, tooling, and test configuration
└── README.md
```

## Quick start

Requires Python 3.10 or newer.

```bash
# Clone the repository
git clone https://github.com/jagruthiig/RAGLab.git
cd RAGLab

# Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install the package and development tools
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Run the tests
pytest
```

## Development principles

1. **Modularity:** ingestion, chunking, retrieval, generation, and evaluation have explicit boundaries.
2. **Reproducibility:** experiments should record their configuration and dataset.
3. **Measurement before claims:** compare methods on the same evaluation questions and corpus.
4. **Inspectable behavior:** preserve source identifiers and evidence so failures can be diagnosed.
5. **Testability:** core logic should be testable without requiring a hosted LLM or paid API.

## Roadmap

- [x] Phase 0 — Repository and project foundation
- [x] Phase 1 — Text/Markdown ingestion and normalized document model
- [x] Phase 2 — Initial fixed-size character chunking and tests
- [ ] Phase 3 — Embeddings and vector indexing
- [ ] Phase 4 — Dense retrieval
- [ ] Phase 5 — BM25 and hybrid retrieval
- [ ] Phase 6 — Reranking
- [ ] Phase 7 — Answer generation and citations
- [ ] Phase 8 — Retrieval and answer evaluation
- [ ] Phase 9 — Experiment runner and comparison dashboard
- [ ] Phase 10 — Deployment, documentation, and reproducibility

## Current status

**Milestone 2: initial chunking foundation.** RAGLab now loads normalized text/Markdown documents and splits them into deterministic, overlapping character chunks while preserving source metadata and character offsets. Token-aware and structure-aware chunking, indexing, retrieval, and generation are upcoming milestones.

## License

A license will be selected and added in a later milestone.
