"""
Retriever
Combines the Embedder + VectorStore into a single retrieval interface.
Also handles context formatting (de-duplication, truncation, source labelling).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

from rag.chunker import Chunk
from rag.embedder import Embedder
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RetrievedContext:
    """Container for retrieved chunks + a pre-formatted string for the LLM."""

    def __init__(self, results: List[Tuple[Chunk, float]]) -> None:
        self.results = results                              # [(Chunk, score), …]
        self.chunks: List[Chunk] = [r[0] for r in results]
        self.scores: List[float] = [r[1] for r in results]

    def format_context(self, max_tokens: int = 8000) -> str:
        """
        Build the context block injected into the LLM prompt.
        Each chunk is labelled with its source file + page (if available).
        Truncated to ~max_tokens characters (rough approximation).
        """
        parts: List[str] = []
        char_budget = max_tokens * 4         # ~4 chars per token
        used = 0

        for i, (chunk, score) in enumerate(self.results, start=1):
            src = Path(chunk.source).name
            page_info = f" (page {chunk.page})" if chunk.page else ""
            header = f"[Source {i}: {src}{page_info}]"
            block = f"{header}\n{chunk.content}"

            if used + len(block) > char_budget:
                # partial inclusion: add what fits
                remaining = char_budget - used
                if remaining > 200:
                    parts.append(block[:remaining] + "…")
                break

            parts.append(block)
            used += len(block)

        return "\n\n---\n\n".join(parts)
    
    @property
    def sources(self) -> list[str]:
        """
        Return unique human-readable source labels.
        Example: EPRI Cycle chemistry guidelines for OT.pdf, page 3
        """
        seen = set()
        output = []

        for chunk, score in self.results:
            src = Path(chunk.source).name
            page = getattr(chunk, "page", None)

            label = f"{src}, page {page}" if page else src

            if label not in seen:
                seen.add(label)
                output.append(label)

        return output

    @property
    def source_details(self) -> list[dict]:
        """
        Return detailed source metadata for debugging/API/UI.
        """
        details = []

        for i, (chunk, score) in enumerate(self.results, start=1):
            details.append({
                "rank": i,
                "source": Path(chunk.source).name,
                "page": getattr(chunk, "page", None),
                "chunk_index": getattr(chunk, "chunk_index", None),
                "score": float(score),
            })

        return details
    
class Retriever:
    """
    High-level retrieval interface.

    Parameters
    ----------
    embedder : Embedder
    vector_store : VectorStore
    top_k : int
        Number of chunks to retrieve per query.
    score_threshold : float | None
        Minimum similarity score to include (None = no filter).
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievedContext:
        """
        Embed *query* and return the most relevant context chunks.

        Parameters
        ----------
        query : str
            The user question.
        top_k : int, optional
            Override the default top_k for this call.

        Returns
        -------
        RetrievedContext
        """
        k = top_k or self.top_k
        query_embedding = self.embedder.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=k)

        if self.score_threshold is not None:
            results = [(c, s) for c, s in results if s >= self.score_threshold]

        logger.info(
            "Retrieved %d chunks for query: %s…",
            len(results),
            query[:60],
        )
        return RetrievedContext(results)