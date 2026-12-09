"""Embedding interfaces and a local TF-IDF embedder.

The default embedder is :class:`TfidfEmbedder`, written here by hand:
tokenise, count term frequencies, weight by inverse document frequency,
L2-normalise. No model download, no network, no API key.

Anything that implements :class:`Embedder` can be dropped in instead —
the Bedrock adapter lives in ``bedrock.py`` and is only used when you
construct it yourself.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")

# Words that carry no topical meaning. The TF-IDF embedder drops them
# so a question like "What is the capital of France?" does not match
# every document just because they share "the" and "is"; the
# extractive LLM and the groundedness check use the same list.
STOPWORDS = frozenset(
    """
    a an the is are was were be been being do does did have has had will would
    can could should may might what which who whom whose when where why how
    of in on at to for with by from as and or but if then than so such it its
    this that these those there here i you he she we they me him her us them
    my your his our their not no yes
    """.split()
)


def _stem(token: str) -> str:
    """Very small suffix stemmer: bikes -> bike, returned -> return.

    Only strips a suffix when at least 3 characters remain, so short
    words are left alone. This is not a real stemmer (no Porter rules),
    just enough that "return" matches "returned" in retrieval and in
    the extractive LLM's overlap scoring.
    """
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    if token.endswith("es") and len(token) - 2 >= 3:
        # Only strip "es" where it is a real plural ending: boxes, classes.
        if token[-3] in "sxz" or token.endswith(("ches", "shes")):
            return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, lightly stemmed. Small and
    predictable on purpose."""
    return [_stem(t) for t in _TOKEN.findall(text.lower())]


class Embedder(Protocol):
    """Anything that turns text into fixed-size float vectors."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(n_texts, dim)`` float32 array, rows L2-normalised."""
        ...


def _content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords — what the TF-IDF model actually indexes."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


class TfidfEmbedder:
    """TF-IDF embeddings fitted on the corpus you index.

    Vocabulary and IDF weights are learned from the documents passed to
    :meth:`fit` (or to the first :meth:`embed` call). Query terms that
    never appeared in the corpus get no weight, which is the honest
    behaviour for a corpus-fitted model: it cannot represent words it
    has never seen.
    """

    def __init__(self, min_df: int = 1) -> None:
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._fitted = False

    @property
    def dim(self) -> int:
        return len(self.vocab)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        doc_freq: Counter[str] = Counter()
        for text in texts:
            for token in set(_content_tokens(text)):
                doc_freq[token] += 1
        n_docs = max(len(texts), 1)
        kept = sorted(t for t, df in doc_freq.items() if df >= self.min_df)
        self.vocab = {token: i for i, token in enumerate(kept)}
        # Smoothed IDF: log((1 + N) / (1 + df)) + 1, so a term in every
        # document still carries some weight instead of zero.
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[t])) + 1.0 for t in kept],
            dtype=np.float32,
        )
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(_content_tokens(text))
            for token, count in counts.items():
                col = self.vocab.get(token)
                if col is None:
                    continue
                # Sublinear term frequency: 1 + log(tf).
                vectors[row, col] = (1.0 + math.log(count)) * self.idf[col]
            norm = float(np.linalg.norm(vectors[row]))
            if norm > 0:
                vectors[row] /= norm
        return vectors
