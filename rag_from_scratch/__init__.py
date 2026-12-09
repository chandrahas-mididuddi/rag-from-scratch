"""RAG from scratch: hand-rolled chunking, TF-IDF embeddings, a FAISS
index, thresholded retrieval, and a groundedness check.

Everything runs offline. The default embedding model is a TF-IDF
embedder written in this package, and the default LLM is a local
extractive stand-in that only repeats sentences from the retrieved
context. The Bedrock adapters in ``bedrock.py`` are optional: they are
only used if you construct them yourself, and they import boto3 lazily,
so importing this package never needs AWS credentials or network.
"""

from rag_from_scratch.chunking import (
    Chunk,
    FixedSizeChunker,
    SentenceChunker,
)
from rag_from_scratch.embeddings import Embedder, TfidfEmbedder
from rag_from_scratch.groundedness import groundedness_score
from rag_from_scratch.llm import FakeLLM, LLM
from rag_from_scratch.pipeline import Answer, RAGPipeline
from rag_from_scratch.retrieval import RetrievedChunk, Retriever
from rag_from_scratch.store import FaissVectorStore

__all__ = [
    "Answer",
    "Chunk",
    "Embedder",
    "FaissVectorStore",
    "FakeLLM",
    "FixedSizeChunker",
    "LLM",
    "RAGPipeline",
    "RetrievedChunk",
    "Retriever",
    "SentenceChunker",
    "TfidfEmbedder",
    "groundedness_score",
]

__version__ = "0.1.0"
