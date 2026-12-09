"""Answer generation behind a small LLM interface.

The default is :class:`FakeLLM`: it does not generate anything new.
It scores every sentence in the retrieved context by how many content
words it shares with the question, returns the best one or two, and
says it does not know when nothing in the context matches. That is
deliberate — an extractive stand-in can never hallucinate a fact that
is not in the context, which makes the groundedness check meaningful
instead of circular.

A real model plugs in through the same :class:`LLM` protocol; the
Bedrock adapter lives in ``bedrock.py`` and is only used when you
construct it yourself.
"""

from __future__ import annotations

import re
from typing import Protocol

from rag_from_scratch.chunking import split_sentences
from rag_from_scratch.embeddings import STOPWORDS, tokenize

_ABSTAIN = "I don't know based on the provided documents."


class LLM(Protocol):
    """Anything that turns a question + context into an answer string."""

    model_name: str

    def generate(self, question: str, context: str) -> str: ...


def _content_words(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}


class FakeLLM:
    """Extractive stand-in: answers only with sentences from the context."""

    model_name = "fake-extractive-v1"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, context: str) -> str:
        question_words = _content_words(question)
        if not question_words or not context.strip():
            return _ABSTAIN
        scored: list[tuple[int, str]] = []
        for sentence in split_sentences(context):
            overlap = len(question_words & _content_words(sentence))
            if overlap > 0:
                scored.append((overlap, sentence))
        if not scored:
            return _ABSTAIN
        # Highest overlap first; keep the original order among ties so
        # the answer reads in document order.
        scored.sort(key=lambda item: -item[0])
        picked = scored[: self.max_sentences]
        order = {s: i for i, s in enumerate(split_sentences(context))}
        picked.sort(key=lambda item: order[item[1]])
        return " ".join(sentence for _, sentence in picked)
