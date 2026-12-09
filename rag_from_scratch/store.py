"""A FAISS vector store for the chunks.

Vectors are L2-normalised before indexing and stored in a
``IndexFlatIP`` index, so inner product equals cosine similarity.
The index and the chunk metadata are saved side by side: the FAISS
index file plus a JSON file with the chunk texts, so a loaded store
can return the original text for a hit.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from rag_from_scratch.chunking import Chunk


class FaissVectorStore:
    """Exact-search FAISS index over normalised vectors."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return self.index.ntotal

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add chunks with their (already normalised) vectors."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have dim {self.dim}, got {vectors.shape[1]}")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        """Return ``(chunk, cosine_similarity)`` pairs, best first."""
        if len(self) == 0:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        k = min(top_k, len(self))
        scores, ids = self.index.search(query, k)
        return [
            (self.chunks[int(i)], float(s))
            for i, s in zip(ids[0], scores[0])
            if i >= 0
        ]

    def save(self, directory: str | Path) -> None:
        """Save the index and chunk metadata into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        meta = [
            {
                "text": c.text,
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in self.chunks
        ]
        (directory / "chunks.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "FaissVectorStore":
        """Load a store previously saved with :meth:`save`."""
        directory = Path(directory)
        index = faiss.read_index(str(directory / "index.faiss"))
        store = cls(index.d)
        store.index = index
        meta = json.loads((directory / "chunks.json").read_text())
        store.chunks = [Chunk(**item) for item in meta]
        return store
