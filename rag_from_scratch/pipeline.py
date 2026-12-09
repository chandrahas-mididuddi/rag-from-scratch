"""The end-to-end pipeline: chunk, embed, index, retrieve, generate.

Build it once from a folder of plain-text documents, then ask
questions. Each answer carries the retrieved chunks and a groundedness
score, so you can see what the answer was based on and whether the
words in it are actually backed by the context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rag_from_scratch.chunking import Chunk, SentenceChunker
from rag_from_scratch.embeddings import TfidfEmbedder
from rag_from_scratch.groundedness import groundedness_score
from rag_from_scratch.llm import FakeLLM, LLM
from rag_from_scratch.retrieval import RetrievedChunk, Retriever
from rag_from_scratch.store import FaissVectorStore


@dataclass
class Answer:
    question: str
    answer: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    groundedness: dict = field(default_factory=dict)
    abstained: bool = False

    @property
    def groundedness_score(self) -> float:
        return float(self.groundedness.get("score", 0.0))


def load_documents(directory: str | Path) -> list[tuple[str, str]]:
    """Load ``*.txt`` files as ``(doc_id, text)`` pairs, sorted by name."""
    docs = []
    for path in sorted(Path(directory).glob("*.txt")):
        docs.append((path.stem, path.read_text(encoding="utf-8")))
    return docs


class RAGPipeline:
    """A small RAG system built from the pieces in this package."""

    def __init__(
        self,
        chunker: SentenceChunker | None = None,
        embedder: TfidfEmbedder | None = None,
        llm: LLM | None = None,
        top_k: int = 3,
        # 0.05 by default: low enough to keep any real match, high enough
        # to drop zero-similarity hits (e.g. a question whose words never
        # appear in the corpus) instead of answering from nothing.
        score_threshold: float = 0.05,
    ) -> None:
        self.chunker = chunker or SentenceChunker()
        self.embedder = embedder or TfidfEmbedder()
        # One sentence per answer by default: the extractive LLM picks
        # the single best-matching sentence, which keeps answers
        # focused instead of appending a second, loosely related one.
        self.llm = llm or FakeLLM(max_sentences=1)
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.store: FaissVectorStore | None = None
        self.retriever: Retriever | None = None
        self.chunks: list[Chunk] = []

    def build(self, documents: list[tuple[str, str]]) -> "RAGPipeline":
        """Chunk, embed and index a list of ``(doc_id, text)`` pairs."""
        self.chunks = []
        for doc_id, text in documents:
            self.chunks.extend(self.chunker.chunk(text, doc_id))
        texts = [c.text for c in self.chunks]
        vectors = self.embedder.embed(texts)
        self.store = FaissVectorStore(self.embedder.dim)
        self.store.add(self.chunks, vectors)
        self.retriever = Retriever(
            self.store,
            self.embedder,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        return self

    @classmethod
    def from_directory(
        cls, directory: str | Path, **kwargs
    ) -> "RAGPipeline":
        """Build a pipeline from the ``*.txt`` files in ``directory``."""
        return cls(**kwargs).build(load_documents(directory))

    def ask(self, question: str) -> Answer:
        if self.retriever is None:
            raise RuntimeError("Call build() before ask().")
        hits = self.retriever.retrieve(question)
        if not hits:
            return Answer(
                question=question,
                answer="I don't know based on the provided documents.",
                chunks=[],
                groundedness={"score": 0.0, "sentences": []},
                abstained=True,
            )
        context = self.retriever.context_text(hits)
        answer_text = self.llm.generate(question, context)
        abstained = answer_text.startswith("I don't know")
        grounded = groundedness_score(answer_text, context) if not abstained else {
            "score": 0.0,
            "sentences": [],
        }
        return Answer(
            question=question,
            answer=answer_text,
            chunks=hits,
            groundedness=grounded,
            abstained=abstained,
        )
