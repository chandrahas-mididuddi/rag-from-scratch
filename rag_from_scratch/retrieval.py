"""Retrieval: embed the question, search FAISS, drop weak hits.

The score threshold is the point of this module. Top-k alone will
always return *something*, even when nothing in the index is really
about the question. A threshold of, say, 0.15 on cosine similarity
means the pipeline can come back empty — and an empty result is the
honest answer when the corpus has nothing relevant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import Embedder
from rag_from_scratch.store import FaissVectorStore


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    """Top-k search with a minimum-score cutoff."""

    def __init__(
        self,
        store: FaissVectorStore,
        embedder: Embedder,
        top_k: int = 3,
        score_threshold: float = 0.0,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed([question])[0]
        hits = self.store.search(query_vector, self.top_k)
        return [
            RetrievedChunk(chunk=chunk, score=score)
            for chunk, score in hits
            if score >= self.score_threshold
        ]

    def context_text(self, hits: list[RetrievedChunk]) -> str:
        return "\n\n".join(hit.chunk.text for hit in hits)
