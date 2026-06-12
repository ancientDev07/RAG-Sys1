
"""
Vector Store
FAISS-backed store that holds both the embedding index and the
original Chunk objects (for retrieval + citation).

Two index types
---------------
flat   — exact brute-force search (IndexFlatIP).  Perfect for < 50k chunks.
hnsw   — approximate nearest-neighbour (IndexHNSWFlat).  Faster at scale.

Persistence: saves index (.faiss) + chunks (.pkl) to a directory so the
pipeline can restart without re-embedding.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rag.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Thin wrapper around a FAISS index + a list of Chunk objects.

    Parameters
    ----------
    dim : int
        Embedding dimensionality (must match your Embedder).
    index_type : 'flat' | 'hnsw'
    persist_path : str | Path
        Directory where the index and chunks are saved.
    top_k : int
        Default number of results returned by search().
    """

    _INDEX_FILE = "index.faiss"
    _CHUNKS_FILE = "chunks.pkl"

    def __init__(
        self,
        dim: int,
        index_type: str = "hnsw",
        persist_path: str | Path = "./rag_index",
        top_k: int = 8,
    ) -> None:
        self.dim = dim
        self.index_type = index_type
        self.persist_path = Path(persist_path)
        self.top_k = top_k

        self._chunks: List[Chunk] = []
        self._index = self._build_index()

    # ── index construction ──────────────────────

    def _build_index(self):
        try:
            import faiss  # type: ignore
        except ImportError:
            raise ImportError("Install faiss:  pip install faiss-cpu")

        if self.index_type == "flat":
            # exact search, inner product (works with normalised vectors ≡ cosine)
            return faiss.IndexFlatIP(self.dim)
        elif self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(self.dim, 32)   # 32 neighbours per node
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 50
            return index
        else:
            raise ValueError(f"Unknown index_type: {self.index_type!r}")

    # ── add / search ────────────────────────────

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        """
        Add embeddings and their corresponding Chunks to the store.

        Parameters
        ----------
        embeddings : np.ndarray, shape (N, dim)
        chunks : List[Chunk], length N
        """
        assert len(embeddings) == len(chunks), "embeddings and chunks must be same length"
        embeddings = embeddings.astype(np.float32)
        self._index.add(embeddings)
        self._chunks.extend(chunks)
        logger.info(
            "Added %d vectors — total in store: %d", len(chunks), len(self._chunks)
        )

    def search(
        self, query_embedding: np.ndarray, top_k: int | None = None
    ) -> List[Tuple[Chunk, float]]:
        """
        Find the *top_k* most similar chunks.

        Parameters
        ----------
        query_embedding : np.ndarray, shape (1, dim)
        top_k : int, optional — defaults to self.top_k

        Returns
        -------
        List of (Chunk, score) sorted by descending similarity.
        """
        k = top_k or self.top_k
        k = min(k, len(self._chunks))      # can't return more than we have
        if k == 0:
            return []

        query_embedding = query_embedding.astype(np.float32)
        distances, indices = self._index.search(query_embedding, k)

        results: List[Tuple[Chunk, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:                  # FAISS returns -1 for padding
                continue
            results.append((self._chunks[idx], float(dist)))

        return results

    # ── persistence ─────────────────────────────

    def save(self) -> None:
        """Persist index + chunks to disk (self.persist_path)."""
        try:
            import faiss  # type: ignore
        except ImportError:
            raise ImportError("Install faiss:  pip install faiss-cpu")

        self.persist_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.persist_path / self._INDEX_FILE))
        with open(self.persist_path / self._CHUNKS_FILE, "wb") as fh:
            pickle.dump(self._chunks, fh)
        logger.info("Vector store saved to %s (%d chunks)", self.persist_path, len(self._chunks))

    @classmethod
    def load(
        cls,
        persist_path: str | Path,
        dim: int,
        index_type: str = "hnsw",
        top_k: int = 5,
    ) -> "VectorStore":
        """Load a previously saved store from disk."""
        try:
            import faiss  # type: ignore
        except ImportError:
            raise ImportError("Install faiss:  pip install faiss-cpu")

        path = Path(persist_path)
        index_file = path / cls._INDEX_FILE
        chunks_file = path / cls._CHUNKS_FILE

        if not index_file.exists() or not chunks_file.exists():
            raise FileNotFoundError(
                f"No saved index found at {path}. Run pipeline.build() first."
            )

        store = cls(dim=dim, index_type=index_type, persist_path=path, top_k=top_k)
        store._index = faiss.read_index(str(index_file))
        with open(chunks_file, "rb") as fh:
            store._chunks = pickle.load(fh)

        logger.info(
            "Vector store loaded from %s (%d chunks)", path, len(store._chunks)
        )
        return store

    @classmethod
    def exists(cls, persist_path: str | Path) -> bool:
        """Return True if a saved index exists at persist_path."""
        path = Path(persist_path)
        return (path / cls._INDEX_FILE).exists() and (path / cls._CHUNKS_FILE).exists()

    # ── utils ────────────────────────────────────

    def __len__(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        """Wipe the store (in-memory only; call save() to persist the clear)."""
        self._chunks = []
        self._index = self._build_index()
        logger.info("Vector store cleared")
