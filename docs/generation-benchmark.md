# End-to-end generation benchmarks

The retrieval benchmark measures whether relevant material is found. This benchmark sends identical questions through complete RAG pipelines and evaluates the answers they actually generate.

## Python API

Build one `RAGPipeline` per configuration, sharing the same corpus and generator when isolating retrieval strategy. Then call `run_generation_benchmark` from `raglab.generation_benchmark` with a mapping of names to pipelines, the ordered question list, and an output directory. Optionally pass `AnswerReferenceCase` items and matching `AnswerabilityCase` labels. The function returns metrics and saves one JSON record per configuration.

Each record stores answers, cited passage text, latency, provider usage when available, and aggregate metrics. Treat these reports as potentially sensitive; do not commit generated answers or source passages to a public repository.

## Metrics and interpretation

- Answer relevance F1 is token overlap with human-written reference answers, not semantic correctness.
- Citation coverage and validity are structural checks, not proof that evidence entails a claim.
- Abstention metrics require labels in exactly the same order as the benchmark questions.
- Mean and p95 latency cover the complete pipeline response.
- Token totals and estimated generation cost are included only when provider usage is available; cost requires configured token rates.

Runs are sequential and not randomized. Keep corpus, generator, prompt, and runtime conditions constant for a controlled retrieval comparison. Use reviewed claim-level assessments for semantic faithfulness.
