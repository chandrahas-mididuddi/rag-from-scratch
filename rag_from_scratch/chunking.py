"""Hand-rolled document chunking.

Two strategies, both implemented here from scratch:

* :class:`FixedSizeChunker` — cuts text into character windows of a
  fixed size with a fixed overlap. Simple, predictable, and blind to
  sentence boundaries.
* :class:`SentenceChunker` — splits on sentence boundaries, then packs
  whole sentences into a chunk until the next sentence would exceed the
  size limit. The next chunk starts by re-using the last few sentences
  of the previous chunk, so a fact that straddles a boundary is still
  retrievable in one piece.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class Chunk:
    """One piece of a document, ready to embed."""

    text: str
    doc_id: str
    chunk_index: int
    start_char: int = 0
    end_char: int = 0


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on ``.``/``!``/``?`` followed by space.

    This is a small heuristic, not a full sentence segmenter: it keeps
    abbreviations like "e.g." together only when no capital follows, and
    it never splits inside a number like "3.5". Good enough for the
    short plain-text documents this repo ships with.
    """
    sentences = [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]
    return sentences


class FixedSizeChunker:
    """Cut text into fixed-size character windows with overlap."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        if not text:
            return []
        chunks: list[Chunk] = []
        start = 0
        index = 0
        step = self.chunk_size - self.overlap
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end]
            chunks.append(
                Chunk(
                    text=piece,
                    doc_id=doc_id,
                    chunk_index=index,
                    start_char=start,
                    end_char=end,
                )
            )
            index += 1
            if end == len(text):
                break
            start += step
        return chunks


class SentenceChunker:
    """Pack whole sentences into chunks up to ``max_chars``.

    Sentences are added in order until the next one would push the chunk
    past ``max_chars``. The next chunk then starts with the trailing
    sentences of the previous chunk whose combined length fits inside
    ``overlap_chars``, so neighbouring chunks share context.
    """

    def __init__(self, max_chars: int = 500, overlap_chars: int = 100) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= overlap_chars < max_chars:
            raise ValueError("overlap_chars must be >= 0 and smaller than max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        sentences = split_sentences(text)
        if not sentences:
            return []
        chunks: list[Chunk] = []
        index = 0
        current: list[str] = []
        current_len = 0
        start_sentence = 0
        # Character offset of each sentence in the original text, so we
        # can report where a chunk came from.
        offsets = _sentence_offsets(text, sentences)
        for i, sentence in enumerate(sentences):
            extra = len(sentence) + (1 if current else 0)
            if current and current_len + extra > self.max_chars:
                end = offsets[i - 1] + len(sentences[i - 1])
                chunks.append(
                    Chunk(
                        text=" ".join(current),
                        doc_id=doc_id,
                        chunk_index=index,
                        start_char=offsets[start_sentence],
                        end_char=end,
                    )
                )
                index += 1
                # Overlap: carry trailing sentences that fit in the budget.
                carried: list[str] = []
                carried_len = 0
                for s in reversed(current):
                    if carried_len + len(s) + (1 if carried else 0) > self.overlap_chars:
                        break
                    carried.insert(0, s)
                    carried_len += len(s) + (1 if len(carried) > 1 else 0)
                # The carried sentences are the tail of `current`.
                start_sentence = i - len(carried)
                current = carried
                current_len = sum(len(s) for s in carried) + max(len(carried) - 1, 0)
            current.append(sentence)
            current_len += extra
        if current:
            chunks.append(
                Chunk(
                    text=" ".join(current),
                    doc_id=doc_id,
                    chunk_index=index,
                    start_char=offsets[start_sentence],
                    end_char=offsets[-1] + len(sentences[-1]),
                )
            )
        return chunks


def _sentence_offsets(text: str, sentences: list[str]) -> list[int]:
    """Find the start offset of each sentence in the original text."""
    offsets: list[int] = []
    cursor = 0
    for sentence in sentences:
        pos = text.find(sentence, cursor)
        if pos == -1:  # pragma: no cover - defensive, sentences came from text
            pos = cursor
        offsets.append(pos)
        cursor = pos + len(sentence)
    return offsets
