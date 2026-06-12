# """
# Embedder
# Converts text (or Chunks) into dense vector embeddings using
# sentence-transformers (local, no API key needed).

# The default model `all-MiniLM-L6-v2` is ~22 MB, fast on CPU, and produces
# 384-dimensional embeddings — a great balance for most RAG use cases.
# For higher accuracy swap to `all-mpnet-base-v2` (768-d) or a domain model.
# """
# from __future__ import annotations

# import logging
# from typing import List

# import numpy as np

# from rag.chunker import Chunk

# logger = logging.getLogger(__name__)


# class Embedder:
#     """
#     Lazily loads a sentence-transformers model and encodes text batches.

#     Parameters
#     ----------
#     model_name : str
#         Any model from https://www.sbert.net/docs/pretrained_models.html
#     batch_size : int
#         Chunks encoded per forward pass.
#     device : str
#         'cpu' or 'cuda'.
#     """

#     def __init__(
#         self,
#         model_name: str = "all-MiniLM-L6-v2",
#         batch_size: int = 64,
#         device: str = "cpu",
#     ) -> None:
#         self.model_name = model_name
#         self.batch_size = batch_size
#         self.device = device
#         self._model = None          # lazy-loaded

#     # ── lazy model load ─────────────────────────

#     @property
#     def model(self):
#         if self._model is None:
#             try:
#                 from sentence_transformers import SentenceTransformer  # type: ignore
#             except ImportError:
#                 raise ImportError(
#                     "Install sentence-transformers:  "
#                     "pip install sentence-transformers"
#                 )
#             logger.info("Loading embedding model: %s", self.model_name)
#             self._model = SentenceTransformer(self.model_name, device=self.device)
#             logger.info("Embedding model loaded — dim=%d", self.embedding_dim)
#         return self._model

#     @property
#     def embedding_dim(self) -> int:
#         return self.model.get_sentence_embedding_dimension()

#     # ── public API ──────────────────────────────

#     def embed_texts(self, texts: List[str]) -> np.ndarray:
#         """
#         Encode a list of strings.

#         Returns
#         -------
#         np.ndarray of shape (N, embedding_dim), dtype float32
#         """
#         if not texts:
#             return np.empty((0, self.embedding_dim), dtype=np.float32)

#         logger.info("Embedding %d texts (batch_size=%d)…", len(texts), self.batch_size)
#         embeddings = self.model.encode(
#             texts,
#             batch_size=self.batch_size,
#             show_progress_bar=len(texts) > 100,
#             convert_to_numpy=True,
#             normalize_embeddings=True,      # cosine similarity via dot product
#         )
#         return embeddings.astype(np.float32)

#     def embed_chunks(self, chunks: List[Chunk]) -> np.ndarray:
#         """Convenience wrapper: embed the .content of each Chunk."""
#         return self.embed_texts([c.content for c in chunks])

#     def embed_query(self, query: str) -> np.ndarray:
#         """
#         Embed a single query string.

#         Returns shape (1, embedding_dim) — ready for FAISS search.
#         """
#         return self.embed_texts([query])


"""
Embedder
Converts text / Chunks into dense vector embeddings.

Three providers — all run 100% locally, no HuggingFace account needed:

  Provider | How it downloads | Needs HF? | Best for
  ─────────────────────────────────────────────────────────────────────
  "ollama" | ollama pull <model> | ❌ No | Already using Ollama
  "fastembed" | Qdrant CDN (auto) | ❌ No | Lightest setup
  "sentence_transformers" | HF Hub | ⚠️ Optional | Widest model choice

Default: "ollama" (reuses your existing Ollama server, zero extra setup)

Usage
-----
    from rag.embedder import build_embedder
    from config import RAGConfig

    embedder = build_embedder(RAGConfig())
    vectors = embedder.embed_texts(["hello world"])
    query_v = embedder.embed_query("what is X?")
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from rag.chunker import Chunk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────

class BaseEmbedder(ABC):

    @property
    @abstractmethod
    def embedding_dim(self) -> int: ...

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray: ...

    def embed_chunks(self, chunks: List[Chunk]) -> np.ndarray:
        return self.embed_texts([c.content for c in chunks])

    def embed_query(self, query: str) -> np.ndarray:
        """Returns shape (1, dim) — ready for FAISS search."""
        return self.embed_texts([query])


# ─────────────────────────────────────────────────────────────
# Provider 1 — Ollama (recommended: zero extra setup)
# ─────────────────────────────────────────────────────────────

class OllamaEmbedder(BaseEmbedder):
    """
    Uses your already-running Ollama server for embeddings.
    No HuggingFace, no extra downloads beyond the model pull.

    Pull a model first (one-time):
        ollama pull nomic-embed-text ← best all-rounder (274 MB)
        ollama pull mxbai-embed-large ← highest accuracy (670 MB)
        ollama pull all-minilm ← smallest / fastest (46 MB)

    Parameters
    ----------
    model : str
        Any embedding model installed in your Ollama instance.
    base_url : str
        Ollama server (default: http://localhost:11434).
    """

    # Approximate dims for common models — we auto-detect on first call
    _KNOWN_DIMS = {
        "nomic-embed-text": 768,
        "mxbai-embed-large": 1024,
        "all-minilm": 384,
        "nomic-embed-text:latest": 768,
        "mxbai-embed-large:latest": 1024,
        "all-minilm:latest": 384,
    }

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = self._build_client()
        self._dim: int | None = self._KNOWN_DIMS.get(model)

    def _build_client(self):
        try:
            import ollama # type: ignore
        except ImportError:
            raise ImportError(
                "Install ollama: pip install ollama\n"
                "And make sure Ollama is running: ollama serve\n"
                "Then pull an embedding model: ollama pull nomic-embed-text"
            )
        return ollama.Client(host=self.base_url)

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            # Auto-detect by embedding a test string
            v = self._embed_one("test")
            self._dim = len(v)
        return self._dim

    def _embed_one(self, text: str) -> list:
        resp = self._client.embed(model=self.model, input=text)
        # ollama>=0.3: resp.embeddings[0] older: resp['embedding']
        if hasattr(resp, "embeddings"):
            return resp.embeddings[0]
        return resp["embedding"]

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        logger.info("Ollama embed — model=%s n=%d", self.model, len(texts))

        # Batch via the embed endpoint (supports list input in ollama>=0.3)
        try:
            resp = self._client.embed(model=self.model, input=texts)
            if hasattr(resp, "embeddings"):
                vecs = resp.embeddings
            else:
                vecs = resp["embeddings"]
        except Exception:
            # Fallback: embed one at a time
            vecs = [self._embed_one(t) for t in texts]

        arr = np.array(vecs, dtype=np.float32)
        # Normalise to unit length (cosine similarity = dot product)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms


# ─────────────────────────────────────────────────────────────
# Provider 2 — FastEmbed (lightest install, Qdrant CDN)
# ─────────────────────────────────────────────────────────────

class FastEmbedEmbedder(BaseEmbedder):
    """
    Uses the `fastembed` library by Qdrant.
    Downloads models from Qdrant's CDN — no HuggingFace account ever needed.

    Install: pip install fastembed

    Good models (auto-downloaded on first use):
        BAAI/bge-small-en-v1.5 ← 130 MB, 384-d, fast (default)
        BAAI/bge-base-en-v1.5 ← 420 MB, 768-d, balanced
        BAAI/bge-large-en-v1.5 ← 1.3 GB, 1024-d, best

    Parameters
    ----------
    model_name : str
        Any model from https://qdrant.github.io/fastembed/examples/Supported_Models/
    batch_size : int
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dim: int | None = None

    @property
    def model(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding # type: ignore
            except ImportError:
                raise ImportError(
                    "Install fastembed: pip install fastembed\n"
                    "(No HuggingFace account needed — downloads from Qdrant CDN)"
                )
            logger.info("Loading FastEmbed model: %s", self.model_name)
            self._model = TextEmbedding(self.model_name)
            logger.info("FastEmbed model ready")
        return self._model

    @property
    def embedding_dim(self) -> int:
        if self._dim is None:
            dummy = list(self.model.embed(["test"]))
            self._dim = len(dummy[0])
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        logger.info("FastEmbed — model=%s n=%d", self.model_name, len(texts))
        vecs = list(self.model.embed(texts))
        arr = np.array(vecs, dtype=np.float32)

        # Normalise
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms


# ─────────────────────────────────────────────────────────────
# Provider 3 — sentence-transformers (optional HF token)
# ─────────────────────────────────────────────────────────────

class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Original provider using sentence-transformers + HuggingFace Hub.
    HF token is optional for public models but prevents rate-limiting.

    Set HF_TOKEN env var or pass hf_token= directly.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        device: str = "cpu",
        hf_token: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer # type: ignore
            except ImportError:
                raise ImportError("pip install sentence-transformers")
            logger.info("Loading sentence-transformers model: %s", self.model_name)
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                token=self.hf_token,
            )
        return self._model

    @property
    def embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def build_embedder(config) -> BaseEmbedder:
    """
    Return the correct embedder for config.embedding.provider.

    Provider options
    ----------------
    "ollama" → OllamaEmbedder (no HF, uses Ollama server)
    "fastembed" → FastEmbedEmbedder (no HF, Qdrant CDN)
    "sentence_transformers"→ SentenceTransformerEmbedder (optional HF token)
    """
    ec = config.embedding
    p = getattr(ec, "provider", "ollama")

    if p == "ollama":
        logger.info("Embedder: Ollama — model=%s", ec.ollama_model)
        return OllamaEmbedder(
            model=ec.ollama_model,
            base_url=getattr(ec, "ollama_base_url", "http://localhost:11434"),
        )
    elif p == "fastembed":
        logger.info("Embedder: FastEmbed — model=%s", ec.model_name)
        return FastEmbedEmbedder(
            model_name=ec.model_name,
            batch_size=ec.batch_size,
        )
    elif p == "sentence_transformers":
        logger.info("Embedder: sentence-transformers — model=%s", ec.model_name)
        return SentenceTransformerEmbedder(
            model_name=ec.model_name,
            batch_size=ec.batch_size,
            device=ec.device,
            hf_token=getattr(config, "hf_token", None),
        )
    else:
        raise ValueError(
            f"Unknown embedding provider: {p!r}. "
            "Choose 'ollama', 'fastembed', or 'sentence_transformers'."
        )


# Legacy alias
Embedder = OllamaEmbedder