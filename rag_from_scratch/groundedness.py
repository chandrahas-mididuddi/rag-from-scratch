"""Groundedness check: is the answer actually supported by the context?

A local heuristic, not a judgement model. For each sentence of the
answer it measures how much of the sentence's content (words and
numbers) appears in the retrieved context:

* **word support** — the share of the answer sentence's content words
  that appear anywhere in the context.
* **number check** — numbers in the answer that do not appear in the
  context count against the sentence, because a wrong number is the
  most common way a short factual answer goes wrong.

The score is the mean over answer sentences, in [0, 1]. A score of 1
means every content word and number in the answer is backed by the
context. Treat this as a triage signal, not proof — it catches
unsupported claims, it does not catch a true sentence stitched
together from unrelated context.
"""

from __future__ import annotations

import re

from rag_from_scratch.chunking import split_sentences
from rag_from_scratch.embeddings import tokenize
from rag_from_scratch.llm import _content_words

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def groundedness_score(answer: str, context: str) -> dict:
    """Score ``answer`` against ``context``.

    Returns ``{"score": float, "sentences": [...]}`` where each sentence
    entry has the sentence text, its word support, its number support
    and its combined score.
    """
    context_words = _content_words(context)
    context_numbers = _numbers(context)
    sentences = split_sentences(answer)
    if not sentences:
        return {"score": 0.0, "sentences": []}
    details = []
    total = 0.0
    for sentence in sentences:
        words = _content_words(sentence)
        word_support = (
            len(words & context_words) / len(words) if words else 1.0
        )
        numbers = _numbers(sentence)
        number_support = (
            len(numbers & context_numbers) / len(numbers) if numbers else 1.0
        )
        sentence_score = 0.7 * word_support + 0.3 * number_support
        total += sentence_score
        details.append(
            {
                "sentence": sentence,
                "word_support": round(word_support, 3),
                "number_support": round(number_support, 3),
                "score": round(sentence_score, 3),
            }
        )
    return {"score": round(total / len(sentences), 3), "sentences": details}
