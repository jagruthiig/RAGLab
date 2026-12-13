"""Validate benchmark labels and report dataset coverage."""

from pathlib import Path

from raglab.answer_evaluation import load_answerability_cases
from raglab.benchmark import validate_benchmark_dataset
from raglab.documents import load_directory
from raglab.faithfulness import load_human_claim_cases
from raglab.evaluation_audit import audit_benchmark_reliability


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = ROOT / "data" / "benchmark" / "documents"
CASES_FILE = ROOT / "data" / "benchmark" / "cases.json"
ANSWERABILITY_FILE = ROOT / "data" / "benchmark" / "answerability_cases.json"
CLAIM_JUDGMENTS_FILE = ROOT / "data" / "benchmark" / "claim_judgments.json"


def main() -> None:
    documents = load_directory(DOCUMENTS_DIR)
    report = validate_benchmark_dataset(CASES_FILE, documents)
    print(f"Benchmark version: {report['dataset_version']}")
    print(f"Cases: {report['case_count']}")
    print(f"Passage judgments: {report['passage_judgment_count']}")
    print(f"Split counts: {report['split_counts']}")
    print(f"Held-out test split: {report['has_held_out_test_split']}")
    if report["duplicate_query_texts"]:
        print(f"Repeated query text: {report['duplicate_query_texts']}")
    print(f"Limitations: {report['limitations']}")
    reliability = audit_benchmark_reliability(CASES_FILE)
    print(f"Reliability warnings: {reliability['warning_count']}")
    for warning in reliability["warnings"]:
        print(f"  [{warning['code']}] {warning['case_id']}: {warning['message']}")

    answerability_cases = load_answerability_cases(ANSWERABILITY_FILE)
    answerable = sum(case.answerable for case in answerability_cases)
    print(
        f"Answerability cases: {len(answerability_cases)} "
        f"({answerable} answerable, {len(answerability_cases) - answerable} "
        "unanswerable)"
    )

    claim_cases = load_human_claim_cases(CLAIM_JUDGMENTS_FILE)
    verdict_counts = {
        verdict: sum(case.human_verdict == verdict for case in claim_cases)
        for verdict in ("supported", "contradicted", "insufficient")
    }
    print(f"Human-labelled claim/evidence cases: {len(claim_cases)}")
    print(f"Human verdict counts: {verdict_counts}")


if __name__ == "__main__":
    main()
