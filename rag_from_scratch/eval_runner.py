"""Run the bundled eval set through the pipeline and report results.

A question passes when the answer is grounded in the retrieved
context (groundedness >= 0.5) and contains the expected key terms —
or, for the one off-topic question, when the pipeline abstains instead
of answering from nothing. Every number in the report is measured by
running the pipeline here; nothing is asserted from a guess.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_from_scratch.pipeline import RAGPipeline

PASS_GROUNDEDNESS = 0.5


def load_eval_set(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def run_eval(
    docs_dir: str | Path = "data/docs",
    eval_path: str | Path = "data/eval.jsonl",
    score_threshold: float = 0.05,
) -> dict:
    pipeline = RAGPipeline.from_directory(docs_dir, score_threshold=score_threshold)
    results = []
    for item in load_eval_set(eval_path):
        answer = pipeline.ask(item["question"])
        if item.get("expect_abstain"):
            passed = answer.abstained
            terms_found = True
        else:
            terms_found = all(
                term.lower() in answer.answer.lower()
                for term in item["expected_terms"]
            )
            passed = (
                answer.groundedness_score >= PASS_GROUNDEDNESS and terms_found
            )
        results.append(
            {
                "question": item["question"],
                "expected_terms": item["expected_terms"],
                "answer": answer.answer,
                "retrieved_doc_ids": [hit.chunk.doc_id for hit in answer.chunks],
                "retrieval_scores": [round(hit.score, 3) for hit in answer.chunks],
                "groundedness": answer.groundedness_score,
                "abstained": answer.abstained,
                "terms_found": terms_found,
                "passed": passed,
            }
        )
    n_passed = sum(1 for r in results if r["passed"])
    grounded = [r["groundedness"] for r in results if not r["abstained"]]
    report = {
        "n_questions": len(results),
        "n_passed": n_passed,
        "pass_rate": round(n_passed / len(results), 3) if results else 0.0,
        "mean_groundedness": (
            round(sum(grounded) / len(grounded), 3) if grounded else 0.0
        ),
        "results": results,
    }
    report["markdown"] = _render_markdown(report)
    return report


def _render_markdown(report: dict) -> str:
    lines = [
        "# Eval report",
        "",
        f"Questions: {report['n_questions']}  |  "
        f"Passed: {report['n_passed']}  |  "
        f"Pass rate: {report['pass_rate']:.0%}",
        f"Mean groundedness (answered questions): {report['mean_groundedness']}",
        "",
        "| Question | Groundedness | Passed |",
        "|---|---|---|",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['question']} | {r['groundedness']} | "
            f"{'yes' if r['passed'] else 'no'} |"
        )
    lines.append("")
    lines.append("Per-question detail:")
    lines.append("")
    for r in report["results"]:
        lines.append(f"- **Q:** {r['question']}")
        lines.append(f"  **A:** {r['answer']}")
        lines.append(
            f"  Retrieved: {r['retrieved_doc_ids']} "
            f"(scores {r['retrieval_scores']})"
        )
    return "\n".join(lines)


def main() -> None:
    report = run_eval()
    markdown = report.pop("markdown")
    Path("eval_report.json").write_text(json.dumps(report, indent=2))
    Path("eval_report.md").write_text(markdown)
    print(markdown)
    print("\nWrote eval_report.json and eval_report.md")


if __name__ == "__main__":
    main()
