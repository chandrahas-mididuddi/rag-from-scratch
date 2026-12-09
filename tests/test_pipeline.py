"""Tests for thresholded retrieval, groundedness, and the end-to-end flow."""

from pathlib import Path

import pytest

from rag_from_scratch.groundedness import groundedness_score
from rag_from_scratch.llm import FakeLLM
from rag_from_scratch.pipeline import RAGPipeline
from rag_from_scratch.eval_runner import run_eval

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DOCS = [
    ("models", "The Trailblazer 500 is a mountain bike and costs $1,899. "
               "The Commuter 300 is a city bike and costs $1,199."),
    ("warranty", "Every frame is covered by a 5-year warranty. "
                 "The battery is covered for 2 years."),
]


# --- Retrieval threshold -------------------------------------------------

def test_threshold_drops_weak_hits():
    pipeline = RAGPipeline.from_directory(DATA_DIR / "docs", score_threshold=0.9)
    answer = pipeline.ask("How much does the Trailblazer 500 cost?")
    # Nothing in the corpus scores 0.9 against a TF-IDF query.
    assert answer.chunks == []
    assert answer.abstained


def test_threshold_keeps_strong_hits():
    pipeline = RAGPipeline.from_directory(DATA_DIR / "docs", score_threshold=0.05)
    answer = pipeline.ask("How much does the Trailblazer 500 cost?")
    assert answer.chunks
    assert answer.chunks[0].chunk.doc_id == "models"
    assert answer.chunks[0].score >= 0.05


def test_retrieval_scores_are_descending():
    pipeline = RAGPipeline.from_directory(DATA_DIR / "docs")
    answer = pipeline.ask("How much does the Trailblazer 500 cost?")
    scores = [hit.score for hit in answer.chunks]
    assert scores == sorted(scores, reverse=True)


# --- Fake LLM ------------------------------------------------------------

def test_fake_llm_answers_from_context_only():
    llm = FakeLLM()
    context = ("The Trailblazer 500 costs $1,899. "
               "Shipping is free for orders over $150.")
    assert llm.generate("How much does the Trailblazer 500 cost?", context) == (
        "The Trailblazer 500 costs $1,899."
    )


def test_fake_llm_abstains_when_context_does_not_cover_question():
    llm = FakeLLM()
    context = "Shipping is free for orders over $150."
    assert llm.generate(
        "What is the capital of France?", context
    ) == "I don't know based on the provided documents."
    assert llm.generate("How much does the bike cost?", "") == (
        "I don't know based on the provided documents."
    )


# --- Groundedness --------------------------------------------------------

def test_groundedness_full_when_answer_copies_context():
    context = "The Trailblazer 500 costs $1,899. Shipping is free over $150."
    result = groundedness_score("The Trailblazer 500 costs $1,899.", context)
    assert result["score"] == 1.0


def test_groundedness_zero_when_answer_is_unsupported():
    context = "Shipping is free for orders over $150."
    result = groundedness_score("The bike costs $9,999 and ships in one hour.", context)
    assert result["score"] < 0.5


def test_groundedness_catches_wrong_number():
    context = "The Trailblazer 500 costs $1,899."
    right = groundedness_score("The Trailblazer 500 costs $1,899.", context)
    wrong = groundedness_score("The Roadster 700 costs $2,499.", context)
    assert right["score"] == 1.0
    assert wrong["score"] < right["score"]
    assert wrong["sentences"][0]["number_support"] == 0.0


def test_groundedness_empty_answer_scores_zero():
    assert groundedness_score("", "some context")["score"] == 0.0


# --- End-to-end pipeline ---------------------------------------------------

def test_pipeline_asks_a_question_end_to_end():
    pipeline = RAGPipeline.from_directory(DATA_DIR / "docs")
    answer = pipeline.ask("How much does the Trailblazer 500 cost?")
    assert "$1,899" in answer.answer
    assert not answer.abstained
    assert answer.groundedness_score >= 0.5
    assert answer.chunks[0].chunk.doc_id == "models"


def test_pipeline_abstains_on_off_topic_question():
    pipeline = RAGPipeline.from_directory(DATA_DIR / "docs")
    answer = pipeline.ask("What is the capital of France?")
    assert answer.abstained
    assert answer.chunks == []  # no content words match the corpus at all
    assert answer.answer == "I don't know based on the provided documents."


def test_pipeline_ask_before_build_raises():
    with pytest.raises(RuntimeError):
        RAGPipeline().ask("hello?")


def test_pipeline_build_from_tuples():
    pipeline = RAGPipeline().build(DOCS)
    answer = pipeline.ask("How long is the battery covered for?")
    assert "2 years" in answer.answer


def test_eval_passes_on_the_bundled_set():
    report = run_eval(docs_dir=DATA_DIR / "docs", eval_path=DATA_DIR / "eval.jsonl")
    assert report["n_questions"] == 8
    assert report["n_passed"] == 8
    assert report["pass_rate"] == 1.0
    assert report["mean_groundedness"] >= 0.9
