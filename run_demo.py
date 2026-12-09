"""Demo entry point: ask a question, or run the eval set.

Usage:
    python run_demo.py "How much does the Trailblazer 500 cost?"
    python run_demo.py --eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_from_scratch.eval_runner import run_eval
from rag_from_scratch.pipeline import RAGPipeline

DOCS_DIR = Path(__file__).resolve().parent / "data" / "docs"
EVAL_PATH = Path(__file__).resolve().parent / "data" / "eval.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG from scratch demo.")
    parser.add_argument(
        "question",
        nargs="?",
        default="How much does the Trailblazer 500 cost?",
    )
    parser.add_argument("--eval", action="store_true", help="run the bundled eval set")
    args = parser.parse_args()

    if args.eval:
        report = run_eval(docs_dir=DOCS_DIR, eval_path=EVAL_PATH)
        print(report["markdown"])
        return

    pipeline = RAGPipeline.from_directory(DOCS_DIR, score_threshold=0.05)
    result = pipeline.ask(args.question)
    print(f"Q: {result.question}\n")
    print(f"A: {result.answer}\n")
    print("Retrieved:")
    for hit in result.chunks:
        print(f"  - {hit.chunk.doc_id} (chunk {hit.chunk.chunk_index}, "
              f"score {hit.score:.3f})")
    print(f"\nGroundedness: {result.groundedness_score}")
    if result.abstained:
        print("The pipeline abstained: nothing retrieved was relevant enough.")


if __name__ == "__main__":
    main()
