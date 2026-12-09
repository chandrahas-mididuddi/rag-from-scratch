"""Tests for the TF-IDF embedder and the FAISS store round-trip."""

import numpy as np
import pytest

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import TfidfEmbedder, tokenize
from rag_from_scratch.store import FaissVectorStore


DOCS = [
    "The Trailblazer 500 mountain bike costs $1,899.",
    "The Commuter 300 city bike costs $1,199.",
    "Shipping is free for orders over $150.",
]


def test_tokenize_lowercases_and_stems():
    assert tokenize("Bikes Returned Quickly") == ["bike", "return", "quickly"]
    assert tokenize("$1,899 and 30 days") == ["1", "899", "and", "30", "day"]


def test_tfidf_vectors_are_normalised_and_same_dim():
    embedder = TfidfEmbedder().fit(DOCS)
    vectors = embedder.embed(DOCS)
    assert vectors.shape == (3, embedder.dim)
    assert embedder.dim > 0
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0)


def test_tfidf_related_texts_score_higher_than_unrelated():
    embedder = TfidfEmbedder().fit(DOCS)
    query = embedder.embed(["How much does the Trailblazer 500 cost?"])[0]
    doc_vectors = embedder.embed(DOCS)
    sims = doc_vectors @ query
    assert sims[0] > sims[2]  # bike price doc beats the shipping doc


def test_tfidf_unseen_words_give_zero_vector():
    embedder = TfidfEmbedder().fit(DOCS)
    vector = embedder.embed(["zebra quokka xylophone"])[0]
    assert np.allclose(vector, 0.0)


def test_faiss_round_trip_returns_same_chunks_in_rank_order(tmp_path):
    embedder = TfidfEmbedder().fit(DOCS)
    vectors = embedder.embed(DOCS)
    chunks = [Chunk(text=t, doc_id=f"doc{i}", chunk_index=0) for i, t in enumerate(DOCS)]
    store = FaissVectorStore(embedder.dim)
    store.add(chunks, vectors)
    assert len(store) == 3

    query = embedder.embed(["Trailblazer 500 price"])[0]
    hits = store.search(query, top_k=2)
    assert len(hits) == 2
    assert hits[0][0].text == DOCS[0]
    assert hits[0][1] >= hits[1][1]  # scores descending
    assert hits[0][1] <= 1.0  # cosine similarity

    # Save, reload, and search again: same top hit.
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    assert len(loaded) == 3
    hits_after = loaded.search(query, top_k=2)
    assert hits_after[0][0].text == DOCS[0]
    assert hits_after[0][1] == pytest.approx(hits[0][1])


def test_faiss_empty_store_returns_no_hits():
    store = FaissVectorStore(dim=8)
    assert store.search(np.zeros(8, dtype=np.float32), top_k=3) == []


def test_faiss_add_rejects_wrong_dim():
    store = FaissVectorStore(dim=4)
    with pytest.raises(ValueError):
        store.add(
            [Chunk(text="x", doc_id="d", chunk_index=0)],
            np.zeros((1, 5), dtype=np.float32),
        )
