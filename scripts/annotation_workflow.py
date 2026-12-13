"""Create and validate independent human annotation rounds."""

from __future__ import annotations

import argparse
from pathlib import Path

from raglab.annotation import create_annotation_template, validate_annotation_file
from raglab.documents import load_directory

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark" / "cases.json"
DOCUMENTS = ROOT / "data" / "benchmark" / "documents"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    template = subparsers.add_parser("template", help="Create an empty annotation round")
    template.add_argument("--output", type=Path, default=ROOT / "data" / "annotations" / "round-1.json")
    validate = subparsers.add_parser("validate", help="Validate completed annotations")
    validate.add_argument("annotation_file", type=Path)
    args = parser.parse_args()
    documents = load_directory(DOCUMENTS)
    document_texts = {doc.metadata["source"]: doc.text for doc in documents}
    if args.command == "template":
        result = create_annotation_template(BENCHMARK, sorted(document_texts), args.output)
        print(f"Created {result['task_count']} annotation tasks: {result['output_path']}")
        print("Complete the annotations list; do not edit the benchmark's existing labels directly.")
    else:
        result = validate_annotation_file(args.annotation_file, BENCHMARK, document_texts)
        print(f"Annotations: {result['annotation_count']} from {result['annotator_count']} annotator(s)")
        print(f"Cases annotated: {result['case_count_annotated']}")
        print(f"Source agreement: {result['source_agreement']}")
        print(f"Passage agreement: {result['passage_agreement']}")
        print(result["note"])


if __name__ == "__main__":
    main()
