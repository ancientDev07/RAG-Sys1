"""
Text Chunker
Splits Document objects into smaller chunks suitable for embedding.

Three strategies
----------------
fixed      — fixed character window with overlap
sentence   — split on sentence boundaries (respects NLP boundaries)
recursive  — tries paragraph → sentence → word splits (best quality, default)
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import List

from .loader import Document

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────

@dataclass
class Chunk:
    """
    A text fragment derived from a Document.
    Carries full provenance for citation in answers.
    """
    content: str
    source: str
    chunk_index: int           # position in the parent document
    page: int | None = None
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.content[:60].replace("\n", " ")
        return f"Chunk(source={self.source!r}, idx={self.chunk_index}, preview={preview!r})"


# ──────────────────────────────────────────────
# Splitting helpers
# ──────────────────────────────────────────────

def _split_fixed(text: str, size: int, overlap: int) -> List[str]:
    """Simple character-window split."""
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def _split_sentences(text: str, size: int, overlap_sentences: int = 1) -> List[str]:
    """
    Split by sentence boundaries then group into windows of ~*size* chars.
    Uses a regex heuristic (no NLTK dependency).
    """
    # Sentence boundary: period/!/?  followed by whitespace + uppercase
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_endings.split(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > size and current:
            chunks.append(" ".join(current))
            # keep overlap
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_len = sum(len(s) for s in current)
        current.append(sent)
        current_len += len(sent)

    if current:
        chunks.append(" ".join(current))

    return chunks


def _split_recursive(text: str, size: int, overlap: int) -> List[str]:
    """
    Recursive character splitting: tries paragraph → newline → sentence → space.
    Mirrors LangChain's RecursiveCharacterTextSplitter logic.
    """
    separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(text: str, separators: List[str]) -> List[str]:
        if len(text) <= size:
            return [text]
        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            # character-level fallback
            return _split_fixed(text, size, overlap)

        parts = text.split(sep)
        chunks: List[str] = []
        current = ""

        for part in parts:
            joined = (current + sep + part).strip() if current else part
            if len(joined) <= size:
                current = joined
            else:
                if current:
                    chunks.append(current)
                if len(part) > size:
                    # recurse on the oversized part
                    chunks.extend(_split(part, remaining))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        # apply overlap by re-merging tiny consecutive chunks
        return _apply_overlap(chunks, size, overlap)

    return _split(text, separators)


def _apply_overlap(chunks: List[str], size: int, overlap: int) -> List[str]:
    """
    Merge tiny chunks and inject a character-level overlap window
    between consecutive chunks.
    """
    if not chunks or overlap == 0:
        return chunks

    merged: List[str] = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            merged.append(chunk)
        else:
            tail = merged[-1][-overlap:]  # trailing overlap from previous
            merged.append((tail + " " + chunk).strip())
    return merged


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

class TextChunker:
    """
    Convert Document objects into Chunk objects.

    Parameters
    ----------
    strategy : 'fixed' | 'sentence' | 'recursive'
    chunk_size : int
        Target character count per chunk.
    chunk_overlap : int
        Characters to overlap between consecutive chunks.
    min_chunk_size : int
        Chunks shorter than this are discarded.
    """

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 50,
    ) -> None:
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Convert a list of Documents into a flat list of Chunks."""
        all_chunks: List[Chunk] = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        logger.info(
            "Chunked %d documents → %d chunks (strategy=%s, size=%d, overlap=%d)",
            len(documents), len(all_chunks), self.strategy, self.chunk_size, self.chunk_overlap,
        )
        return all_chunks

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Split a single Document into Chunks."""
        raw_chunks = self._split_text(doc.content)
        chunks: List[Chunk] = []
        for i, text in enumerate(raw_chunks):
            text = text.strip()
            if len(text) < self.min_chunk_size:
                continue
            chunks.append(
                Chunk(
                    content=text,
                    source=doc.source,
                    chunk_index=i,
                    page=doc.page,
                    metadata={**doc.metadata, "strategy": self.strategy},
                )
            )
        return chunks

    def _split_text(self, text: str) -> List[str]:
        if self.strategy == "fixed":
            return _split_fixed(text, self.chunk_size, self.chunk_overlap)
        elif self.strategy == "sentence":
            return _split_sentences(text, self.chunk_size)
        elif self.strategy == "recursive":
            return _split_recursive(text, self.chunk_size, self.chunk_overlap)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy!r}")
