"""Tests for the two hand-rolled chunkers."""

from rag_from_scratch.chunking import FixedSizeChunker, SentenceChunker, split_sentences


def test_split_sentences_splits_on_boundaries():
    text = "First sentence. Second sentence! Is this third? Yes."
    assert split_sentences(text) == [
        "First sentence.",
        "Second sentence!",
        "Is this third?",
        "Yes.",
    ]


def test_fixed_size_chunker_cuts_windows_with_overlap():
    chunker = FixedSizeChunker(chunk_size=10, overlap=3)
    text = "0123456789abcdefghij"
    chunks = chunker.chunk(text, "doc")
    assert [c.text for c in chunks] == ["0123456789", "789abcdefg", "efghij"]
    assert chunks[0].start_char == 0
    assert chunks[1].start_char == 7
    assert all(c.doc_id == "doc" for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_fixed_size_chunker_short_text_is_one_chunk():
    chunks = FixedSizeChunker(chunk_size=500, overlap=50).chunk("short", "d")
    assert len(chunks) == 1
    assert chunks[0].text == "short"
    assert chunks[0].end_char == 5


def test_fixed_size_chunker_empty_text():
    assert FixedSizeChunker().chunk("", "d") == []


def test_fixed_size_chunker_rejects_bad_params():
    import pytest

    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, overlap=10)


def test_sentence_chunker_keeps_sentences_whole():
    text = (
        "The frame warranty lasts five years. "
        "Wheels are not covered. "
        "The battery is covered for two years. "
        "Claims are reviewed in three days."
    )
    chunks = SentenceChunker(max_chars=60, overlap_chars=0).chunk(text, "d")
    assert len(chunks) == 3
    assert chunks[0].text == "The frame warranty lasts five years. Wheels are not covered."
    assert chunks[1].text == "The battery is covered for two years."
    assert chunks[2].text == "Claims are reviewed in three days."
    # No chunk splits a sentence in half.
    for chunk in chunks:
        assert chunk.text.endswith(".")


def test_sentence_chunker_overlap_repeats_trailing_sentences():
    text = "Alpha one. Beta two. Gamma three. Delta four."
    chunks = SentenceChunker(max_chars=22, overlap_chars=12).chunk(text, "d")
    assert len(chunks) >= 2
    assert chunks[0].text == "Alpha one. Beta two."
    # The second chunk re-uses "Beta two." from the first.
    assert chunks[1].text.startswith("Beta two.")
    assert "Gamma three." in chunks[1].text


def test_sentence_chunker_single_long_sentence_is_one_chunk():
    text = "This is one very long sentence that exceeds the limit."
    chunks = SentenceChunker(max_chars=10, overlap_chars=0).chunk(text, "d")
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_sentence_chunker_empty_text():
    assert SentenceChunker().chunk("", "d") == []


def test_sentence_chunker_offsets_point_into_original():
    text = "First sentence. Second sentence here."
    chunks = SentenceChunker(max_chars=100, overlap_chars=0).chunk(text, "d")
    assert len(chunks) == 1
    assert text[chunks[0].start_char : chunks[0].end_char] == text
