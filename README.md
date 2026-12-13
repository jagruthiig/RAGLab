# RAGLab

[![CI](https://github.com/jagruthiig/RAGLab/actions/workflows/ci.yml/badge.svg)](https://github.com/jagruthiig/RAGLab/actions/workflows/ci.yml)


I'm building RAGLab to understand how a Retrieval-Augmented Generation (RAG) system works under the hood. The aim is to build a document question-answering system, then test different ways of finding useful information from documents.

I'm starting with the basics instead of relying on a large RAG framework. That means writing and testing the smaller pieces first.

## What works right now

- Load UTF-8 .txt and .md files.
- Normalize line endings and keep the original paragraph breaks.
- Give each document a repeatable ID and store its source path.
- Split documents into character-based chunks with optional overlap.
- Create local text embeddings using Sentence Transformers (optional dependency).
- Retrieve relevant chunks with dense vector search and cosine similarity.
- Retrieve matching terms with BM25 keyword search.
- Combine dense and BM25 rankings with reciprocal rank fusion (RRF).
- Rerank retrieved candidates with an optional Sentence Transformers cross-encoder.
- Evaluate retrieval with Recall@K, MRR, and nDCG@K.
- Keep each result linked to its original document and source.
- Generate evidence-grounded answers with source labels using an optional language-model adapter.
- Review saved answers against reference answers and manually reviewed claim support, with evaluation results attached to query traces.

- Check whether generated citation labels refer to retrieved evidence.
- Calculate basic citation precision and sentence-level citation coverage.

PDF support and persistent vector storage are not implemented yet. A first Streamlit interface is available for document upload, question answering, and source inspection. Experiment runs can be saved locally with per-query retrieval diagnostics, including missed evidence, wrong-passage retrieval, low-ranked evidence, repeated sources, and exact duplicate chunk content.

## How the current code fits together

~~~text
Text / Markdown files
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
      Chunks
        |
        +-----------------------+
        |                       |
        v                       v
   DenseRetriever          BM25Retriever
        |                       |
        +-----------+-----------+
                    |
                    v
             HybridRetriever
          (reciprocal rank fusion)
                    |
                    v
             Ranked results
                    |
                    v
             Evaluation metrics
~~~

DenseRetriever uses the same embedding model for document chunks and questions. BM25Retriever ranks chunks by matching query terms. HybridRetriever combines their rankings using RRF instead of adding raw scores, since cosine similarity and BM25 scores are on different scales. All three are in-memory baselines.

## Run it locally

Requires Python 3.10 or newer.

~~~bash
git clone https://github.com/jagruthiig/RAGLab.git
cd RAGLab

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
pytest
~~~

To use the real local embedding model, install the optional dependency too:

~~~bash
pip install -e ".[dev,embeddings]"
~~~

## Try it

Put a .txt or .md file inside data/raw/, then run:

~~~python
from raglab.bm25 import BM25Retriever
from raglab.chunking import chunk_document
from raglab.documents import load_directory
from raglab.embedding import SentenceTransformerEmbedder
from raglab.hybrid import HybridRetriever
from raglab.retrieval import DenseRetriever

documents = load_directory("data/raw")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(document)
]

dense = DenseRetriever(SentenceTransformerEmbedder())
keyword = BM25Retriever()
retriever = HybridRetriever(dense, keyword)
retriever.add_chunks(chunks)

for result in retriever.retrieve("What does the document explain?", top_k=3):
    print(result.score, result.chunk.metadata["source"])
    print(result.chunk.text)
~~~

## Project notes

The implementation notes are in the docs/ folder. Tests live in tests/.

A few choices I'm keeping simple for now:

- Chunk sizes are measured in characters, not tokens.
- Dense search uses exact cosine similarity and stores vectors in memory.
- BM25 stores token counts in memory and matches query terms; it does not understand synonyms by itself.
- Hybrid retrieval uses reciprocal rank fusion. It combines rankings, not raw scores.
- The loaders support plain text and Markdown only.
- I'm adding features in small steps and testing each part before building on it.


## Evaluating retrieval

Create evaluation cases with a query and the IDs of chunks judged relevant. Relevance grades can be integers, with larger values meaning more relevant:

~~~python
from raglab.evaluation import EvaluationCase, evaluate_retriever

cases = [
    EvaluationCase(
        query="What does the document say about attention?",
        relevance={"chunk-id-a": 3, "chunk-id-b": 1},
    ),
]

metrics = evaluate_retriever(retriever, cases, ks=(1, 3, 5))
print(metrics)
~~~

Use the same cases and K values when comparing dense, BM25, and hybrid retrieval. The metrics are only as reliable as the relevance labels.


## Run the retrieval benchmark

The small development benchmark lives in `data/benchmark/`. It contains eight short documents and thirteen questions with source-level relevance labels and exact evidence-span judgments. All questions are currently in the development split; there is no held-out test set. Validate the annotations first, then compare retrieval methods:

~~~powershell
pip install -e ".[dev,embeddings]"
python scripts/validate_benchmark.py
python scripts/run_benchmark.py
~~~

The script prints Recall@K, MRR, and nDCG@K for dense, BM25, and hybrid retrieval using the same queries and labels. This dataset is a smoke-test benchmark for the experiment pipeline, not evidence that one method is universally better.


## Experiment runs

The benchmark runner saves a JSON record for each method under `reports/experiments/`. Records include the run configuration, aggregate metrics, per-query latency, ranked chunks, and relevant chunks that were missed. The API can also repeat one configuration with warm-up passes, save each repetition separately, and summarize metric and latency variation with mean, standard deviation, median, and p95. Run records include a small runtime snapshot; see [docs/experiments.md](docs/experiments.md) for the limits of reproducibility. The Streamlit retrieval lab can inspect a saved run, explore individual question rankings, compare runs using metric deltas and failure attribution, run controlled ablation matrices, repeat one configuration, and statistically compare repeated-run groups with paired bootstrap estimates. It can also shortlist saved configurations by quality and latency, showing the best-quality run, fastest run, and Pareto frontier without combining them into an arbitrary score. Ablation metrics include chunk-, source-, and passage-level retrieval quality, including evidence-span coverage. These comparisons are descriptive rather than statistical significance tests. The output folder is ignored by Git so local runs do not clutter commits. See [docs/experiments.md](docs/experiments.md) for details.


## Reranking

The optional cross-encoder reranker takes the candidate list from a first-stage retriever, scores each query-and-chunk pair, and returns a new ranking. See [docs/reranking.md](docs/reranking.md) for the two-stage retrieval explanation and usage example. Reranking adds inference cost and cannot recover relevant chunks missing from the candidate pool.


## Ask questions over your documents

The RAG pipeline combines a retriever with a text generator. It builds a prompt from retrieved chunks, asks the model to answer only from that evidence, and returns the answer alongside the source chunks used. It also records retrieval-plus-generation latency for each response. Inline citation labels are checked against the retrieved evidence, with structural metrics available.

To use the OpenAI adapter, install its optional dependency and set `OPENAI_API_KEY` in your environment:

~~~powershell
pip install -e ".[generation]"
$env:OPENAI_API_KEY = "your-api-key"
~~~

See [docs/generation.md](docs/generation.md) for an example. The core pipeline can be tested with a fake generator and does not require an API key.


## Check generated citations

The answer-evaluation module checks whether inline labels such as `[S1]` refer to chunks supplied to the model. It also reports citation precision and sentence-level citation coverage. These checks do not prove that a cited chunk supports the claim. See [docs/answer-evaluation.md](docs/answer-evaluation.md) for reference-answer comparisons, human-labelled claim review, and abstention evaluation against answerable/unanswerable questions.


## Evaluate generated answers

The answer-evaluation module includes citation checks, token-overlap precision/recall/F1 against reference answers, abstention metrics against explicit answerability labels, and an integrated `evaluate_rag_run` report. A separate claim-level faithfulness module compares generated claims with retrieved evidence and can validate an automated judge against human-labelled examples. It can also compare named answer runs against the same ordered question set. These are transparent baselines: token overlap is not semantic relevance, and claim support is not automatically judged. See [docs/answer-evaluation.md](docs/answer-evaluation.md).


## Run the API

The FastAPI layer supports uploads, questions, retrieval configuration (BM25/dense/hybrid), benchmark execution, experiment history, individual run details, and two-run comparisons. See [docs/api.md](docs/api.md). Uploaded source files are persisted and the in-memory index is rebuilt at API startup; run a single API instance with persistent storage.



## Run with Docker Compose

The Compose setup starts the FastAPI backend and Streamlit dashboard. The
default local pipeline uses BM25 retrieval and a clearly labelled extractive
answer baseline, so it works without a paid model API.

~~~powershell
Copy-Item .env.example .env
docker compose up --build
~~~

Open the dashboard at http://localhost:8501 and API documentation at
http://localhost:8000/docs. Uploaded documents and experiment records are kept
in named Docker volumes. Both ports bind to localhost by default.

For a public deployment, configure a strong RAGLAB_API_KEY and set
RAGLAB_REQUIRE_API_KEY=true in the hosting environment. Put a TLS-enabled
reverse proxy in front of the services, restrict dashboard access, and use a
persistent volume. For OpenAI generation, set RAGLAB_GENERATOR=openai and
OPENAI_API_KEY. Keep the OpenAI provider key separate from the RAGLab service
API key.

Read [the deployment guide](docs/deployment.md) and [security policy](SECURITY.md)
before exposing an instance. The current JSON stores and rebuilt in-memory
retriever are single-instance components; this is not a horizontally scalable
multi-tenant SaaS deployment.

## Streamlit interface

The Streamlit engineering dashboard connects to FastAPI for document uploads, question answering, citation inspection, retrieval configuration, fixed-benchmark comparisons, per-query failure analysis, and experiment comparison. Install the optional dashboard dependencies and follow [docs/dashboard.md](docs/dashboard.md).


## Response diagnostics

Each query response includes rule-based checks for empty retrieval, abstention despite retrieved evidence, citation problems, and unusually high pipeline latency. These are observable symptoms, not automatic root-cause conclusions. Semantic claim verdicts remain a separate optional evaluation step.


## Pipeline traces

Each successful query receives a trace ID and per-stage timings for retrieval,
score filtering, prompt construction, and generation. Traces are persisted as
local JSON files and exposed through `GET /traces` and `GET /traces/{trace_id}`.


## Trace history and observability

Query traces are persisted as individual JSON files under
`reports/experiments/traces/` by default. The API exposes recent traces at
`GET /traces` and stage-level latency summaries alongside the trace records.
Failed pipeline calls also produce an error trace; the response includes its
ID in the `X-Trace-ID` header. Trace files are local runtime data and are not
committed to the repository by default.


Retrieval traces also include strategy-specific execution details: dense query
embedding and vector-search timings, BM25 tokenization and scoring, hybrid
component rankings and RRF settings, and first-stage/reranking candidate
counts. These measurements help explain one query; repeated experiments are
still needed for reliable performance comparisons.


## Generation usage and cost

The OpenAI adapter captures provider-reported prompt and completion token
counts. Optional input/output prices (USD per million tokens) can be supplied
to estimate cost; no model prices are hard-coded. Token usage and any estimate
are included in query traces and aggregate trace history. Cost is unavailable
unless both rates are configured, and estimates should not be confused with
provider billing.


Trace trade-off analysis groups query records by retrieval configuration and
generation model, then summarizes latency, configured cost estimates, token
usage, citation presence, abstention, and diagnostic status. These answer
signals help with operational inspection but are not semantic correctness
metrics. Compare configurations using the same questions and document set.


### End-to-end answer benchmarking

RAGLab can run the same fixed questions through multiple complete RAG configurations,
then compare answer relevance, citation structure, abstention behavior, latency, token
usage, and estimated generation cost. The FastAPI endpoint is
`POST /experiments/generation-run`; the Retrieval lab tab exposes the same workflow.
See [the generation benchmark notes](docs/generation-benchmark.md).


## Unified experiment reporting

The API endpoint `GET /experiments/report` and Retrieval lab dashboard bring
retrieval benchmark runs, generated-answer benchmark runs, and manually reviewed
query traces into one configuration-level report. Retrieval and generation
metrics are kept separate when their evaluation datasets differ. See
[docs/api.md](docs/api.md) and [docs/dashboard.md](docs/dashboard.md).


## Configuration recommendations

The unified experiment report can feed a multi-objective shortlist through `POST /experiments/recommend-complete`. Set hard minimums for retrieval quality, answer relevance, and manually reviewed faithfulness, plus ceilings for generation latency and per-question cost. RAGLab reports eligible configurations and a Pareto-efficient subset rather than hiding trade-offs in a weighted score. Missing measurements fail a requested constraint. The shortlist is only meaningful when benchmark, corpus, generator, prompt, and runtime conditions are comparable.


Benchmark validation also runs a reliability audit for duplicate or cross-split questions, reused evidence labels, and source/passage annotation mismatches. Metric audits preserve missing values and flag invalid numeric ranges instead of silently treating missing measurements as zero. See [docs/benchmark.md](docs/benchmark.md).


Human benchmark annotations can be created independently from existing labels and checked for source/passage consistency and inter-annotator agreement. See [the annotation workflow](docs/benchmark.md#human-annotation-workflow).


## Run with Docker

Docker Compose starts the API and Streamlit dashboard with persistent volumes for uploaded files and experiment records:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open the dashboard at `http://localhost:8501` and API docs at `http://localhost:8000/docs`. See [deployment notes](docs/deployment.md) for environment variables and current runtime limitations. The container setup does not configure a retrieval pipeline or generator by itself.


## Local pipeline mode

Docker Compose starts a no-paid-API BM25 pipeline by default. Its extractive generator returns a retrieved evidence passage with a citation; it is a smoke-test baseline, not an LLM answer generator. Uploaded .txt and .md documents are stored with filename metadata and re-indexed at API startup. See [deployment notes](docs/deployment.md#local-pipeline-and-restart-recovery) for configuration and limitations.
