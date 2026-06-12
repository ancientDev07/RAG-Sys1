# """
# RAG Pipeline
# Single entry point that wires together:
#   DocumentLoader → TextChunker → Embedder → VectorStore → Retriever → Generator

# Typical usage
# -------------
#     from rag.pipeline import RAGPipeline
#     from config import RAGConfig

#     cfg = RAGConfig()
#     pipeline = RAGPipeline(cfg)
#     pipeline.build("./my_documents")       # index documents once

#     response = pipeline.query("What is the refund policy?")
#     print(response.answer)
#     print("Sources:", response.sources)
# """
# from __future__ import annotations

# import logging
# from pathlib import Path
# from typing import Generator, List

# from config import RAGConfig
# from rag.chunker import TextChunker
# from rag.embedder import Embedder
# from rag.generator import BaseGenerator, GeneratorResponse, build_generator
# from rag.loader import Document, DocumentLoader
# from rag.retriever import Retriever, RetrievedContext
# from rag.vector_store import VectorStore

# logger = logging.getLogger(__name__)


# class RAGPipeline:
#     """
#     Orchestrates the full Retrieval-Augmented Generation pipeline.

#     Parameters
#     ----------
#     config : RAGConfig
#         Central configuration object (see config.py).
#     """

#     def __init__(self, config: RAGConfig) -> None:
#         config.validate()
#         self.config = config

#         # Build components
#         self._loader = DocumentLoader(
#             supported_extensions=config.supported_extensions,
#             recursive=config.recursive_directory_scan,
#         )
#         self._chunker = TextChunker(
#             strategy=config.chunker.strategy,
#             chunk_size=config.chunker.chunk_size,
#             chunk_overlap=config.chunker.chunk_overlap,
#             min_chunk_size=config.chunker.min_chunk_size,
#         )
#         self._embedder = Embedder(
#             model_name=config.embedding.model_name,
#             batch_size=config.embedding.batch_size,
#             device=config.embedding.device,
#         )
#         self._vector_store: VectorStore | None = None   # built in build()
#         self._retriever: Retriever | None = None
#         self._generator: BaseGenerator = build_generator(config)

#     # ── indexing ────────────────────────────────

#     def build(
#         self,
#         source: str | Path | List[str | Path],
#         force_rebuild: bool = False,
#     ) -> "RAGPipeline":
#         """
#         Index documents from a directory path or a list of file paths.

#         If a saved index already exists at config.vector_store.persist_path
#         it is loaded instead of rebuilt (pass force_rebuild=True to override).

#         Parameters
#         ----------
#         source : str | Path | list
#             A directory path OR a list of individual file paths.
#         force_rebuild : bool
#             Re-index even if a saved store exists.

#         Returns
#         -------
#         self  (for chaining)
#         """
#         persist_path = self.config.vector_store.persist_path

#         # Re-use saved index if available
#         if not force_rebuild and VectorStore.exists(persist_path):
#             logger.info("Loading existing index from %s", persist_path)
#             self._vector_store = VectorStore.load(
#                 persist_path=persist_path,
#                 dim=self._embedder.embedding_dim,
#                 index_type=self.config.vector_store.index_type,
#                 top_k=self.config.vector_store.top_k,
#             )
#         else:
#             # Load documents
#             if isinstance(source, (str, Path)):
#                 documents = self._loader.load_directory(source)
#             else:
#                 documents = self._loader.load_files(source)

#             if not documents:
#                 raise ValueError("No documents were loaded. Check the source path / extensions.")

#             # Chunk
#             chunks = self._chunker.chunk_documents(documents)

#             # Embed
#             embeddings = self._embedder.embed_chunks(chunks)

#             # Store
#             self._vector_store = VectorStore(
#                 dim=self._embedder.embedding_dim,
#                 index_type=self.config.vector_store.index_type,
#                 persist_path=persist_path,
#                 top_k=self.config.vector_store.top_k,
#             )
#             self._vector_store.add(embeddings, chunks)
#             self._vector_store.save()

#         # Wire up retriever
#         self._retriever = Retriever(
#             embedder=self._embedder,
#             vector_store=self._vector_store,
#             top_k=self.config.vector_store.top_k,
#         )
#         logger.info("Pipeline ready — %d chunks indexed", len(self._vector_store))
#         return self

#     def add_documents(self, source: str | Path | List[str | Path]) -> None:
#         """
#         Incrementally add more documents to an already-built pipeline.
#         The updated index is persisted automatically.
#         """
#         self._ensure_built()

#         if isinstance(source, (str, Path)):
#             documents = self._loader.load_directory(source)
#         else:
#             documents = self._loader.load_files(source)

#         chunks = self._chunker.chunk_documents(documents)
#         embeddings = self._embedder.embed_chunks(chunks)
#         self._vector_store.add(embeddings, chunks)          # type: ignore[union-attr]
#         self._vector_store.save()                           # type: ignore[union-attr]
#         logger.info("Added %d new chunks; total=%d", len(chunks), len(self._vector_store))  # type: ignore

#     # ── querying ─────────────────────────────────

#     def query(
#         self,
#         question: str,
#         top_k: int | None = None,
#         conversation_history: list | None = None,
#     ) -> GeneratorResponse:
#         """
#         Ask a question and get a grounded answer.

#         Parameters
#         ----------
#         question : str
#         top_k : int, optional — override default retrieval count
#         conversation_history : list[dict], optional
#             Multi-turn history [{role, content}, …]

#         Returns
#         -------
#         GeneratorResponse with .answer, .sources, .input_tokens, etc.
#         """
#         self._ensure_built()
#         context = self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]
#         return self._generator.generate(question, context, conversation_history)

#     def stream_query(
#         self,
#         question: str,
#         top_k: int | None = None,
#         conversation_history: list | None = None,
#     ) -> Generator[str, None, None]:
#         """
#         Streaming version of query().  Yields text tokens as they arrive.

#         Usage
#         -----
#         for token in pipeline.stream_query("What is X?"):
#             print(token, end="", flush=True)
#         """
#         self._ensure_built()
#         context = self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]
#         yield from self._generator.stream(question, context, conversation_history)

#     def retrieve_only(self, question: str, top_k: int | None = None) -> RetrievedContext:
#         """
#         Return raw retrieved context without calling the LLM.
#         Useful for inspection, testing, or custom prompt assembly.
#         """
#         self._ensure_built()
#         return self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]

#     # ── utils ────────────────────────────────────

#     def _ensure_built(self) -> None:
#         if self._retriever is None or self._vector_store is None:
#             raise RuntimeError(
#                 "Pipeline not built yet. Call pipeline.build('<directory>') first."
#             )

#     @property
#     def chunk_count(self) -> int:
#         return len(self._vector_store) if self._vector_store else 0

#     def __repr__(self) -> str:
#         return (
#             f"RAGPipeline(provider={self.config.generator.provider!r}, model={self.config.generator.active_model!r}, "
#             f"embedding={self.config.embedding.model_name!r}, "
#             f"chunks={self.chunk_count})"
#         )

# """
# RAG Pipeline
# Single entry point that wires together:
#   DocumentLoader → TextChunker → Embedder → VectorStore → Retriever → Generator

# Typical usage
# -------------
#     from rag.pipeline import RAGPipeline
#     from config import RAGConfig

#     cfg = RAGConfig()
#     pipeline = RAGPipeline(cfg)
#     pipeline.build("./my_documents")       # index documents once

#     response = pipeline.query("What is the refund policy?")
#     print(response.answer)
#     print("Sources:", response.sources)
# """
# from __future__ import annotations

# import logging
# from pathlib import Path
# from typing import Generator, List

# from config import RAGConfig
# from rag.chunker import TextChunker
# from rag.embedder import Embedder
# from rag.generator import BaseGenerator, GeneratorResponse, build_generator
# from rag.loader import Document, DocumentLoader
# from rag.preprocessor import Preprocessor
# from rag.retriever import Retriever, RetrievedContext
# from rag.vector_store import VectorStore

# logger = logging.getLogger(__name__)


# class RAGPipeline:
#     """
#     Orchestrates the full Retrieval-Augmented Generation pipeline.

#     Parameters
#     ----------
#     config : RAGConfig
#         Central configuration object (see config.py).
#     """

#     def __init__(self, config: RAGConfig) -> None:
#         config.validate()
#         self.config = config

#         # Build components
#         self._loader = DocumentLoader(
#             supported_extensions=config.supported_extensions,
#             recursive=config.recursive_directory_scan,
#         )
#         self._preprocessor = Preprocessor(
#             output_format=getattr(config, 'preprocess_format', 'markdown'),
#             min_content_length=getattr(config, 'min_content_length', 100),
#         )
#         self._chunker = TextChunker(
#             strategy=config.chunker.strategy,
#             chunk_size=config.chunker.chunk_size,
#             chunk_overlap=config.chunker.chunk_overlap,
#             min_chunk_size=config.chunker.min_chunk_size,
#         )
#         self._embedder = Embedder(
#             model_name=config.embedding.model_name,
#             batch_size=config.embedding.batch_size,
#             device=config.embedding.device,
#         )
#         self._vector_store: VectorStore | None = None   # built in build()
#         self._retriever: Retriever | None = None
#         self._generator: BaseGenerator = build_generator(config)

#     # ── indexing ────────────────────────────────

#     def build(
#         self,
#         source: str | Path | List[str | Path],
#         force_rebuild: bool = False,
#     ) -> "RAGPipeline":
#         """
#         Index documents from a directory path or a list of file paths.

#         If a saved index already exists at config.vector_store.persist_path
#         it is loaded instead of rebuilt (pass force_rebuild=True to override).

#         Parameters
#         ----------
#         source : str | Path | list
#             A directory path OR a list of individual file paths.
#         force_rebuild : bool
#             Re-index even if a saved store exists.

#         Returns
#         -------
#         self  (for chaining)
#         """
#         persist_path = self.config.vector_store.persist_path

#         # Re-use saved index if available
#         if not force_rebuild and VectorStore.exists(persist_path):
#             logger.info("Loading existing index from %s", persist_path)
#             self._vector_store = VectorStore.load(
#                 persist_path=persist_path,
#                 dim=self._embedder.embedding_dim,
#                 index_type=self.config.vector_store.index_type,
#                 top_k=self.config.vector_store.top_k,
#             )
#         else:
#             # Load documents
#             if isinstance(source, (str, Path)):
#                 documents = self._loader.load_directory(source)
#             else:
#                 documents = self._loader.load_files(source)

#             if not documents:
#                 raise ValueError("No documents were loaded. Check the source path / extensions.")

#             # Preprocess (clean + structure)
#             documents = self._preprocessor.process(documents)

#             # Chunk
#             chunks = self._chunker.chunk_documents(documents)

#             # Embed
#             embeddings = self._embedder.embed_chunks(chunks)

#             # Store
#             self._vector_store = VectorStore(
#                 dim=self._embedder.embedding_dim,
#                 index_type=self.config.vector_store.index_type,
#                 persist_path=persist_path,
#                 top_k=self.config.vector_store.top_k,
#             )
#             self._vector_store.add(embeddings, chunks)
#             self._vector_store.save()

#         # Wire up retriever
#         self._retriever = Retriever(
#             embedder=self._embedder,
#             vector_store=self._vector_store,
#             top_k=self.config.vector_store.top_k,
#         )
#         logger.info("Pipeline ready — %d chunks indexed", len(self._vector_store))
#         return self

#     def add_documents(self, source: str | Path | List[str | Path]) -> None:
#         """
#         Incrementally add more documents to an already-built pipeline.
#         The updated index is persisted automatically.
#         """
#         self._ensure_built()

#         if isinstance(source, (str, Path)):
#             documents = self._loader.load_directory(source)
#         else:
#             documents = self._loader.load_files(source)

#         chunks = self._chunker.chunk_documents(documents)
#         embeddings = self._embedder.embed_chunks(chunks)
#         self._vector_store.add(embeddings, chunks)          # type: ignore[union-attr]
#         self._vector_store.save()                           # type: ignore[union-attr]
#         logger.info("Added %d new chunks; total=%d", len(chunks), len(self._vector_store))  # type: ignore

#     # ── querying ─────────────────────────────────

#     def query(
#         self,
#         question: str,
#         top_k: int | None = None,
#         conversation_history: list | None = None,
#     ) -> GeneratorResponse:
#         """
#         Ask a question and get a grounded answer.

#         Parameters
#         ----------
#         question : str
#         top_k : int, optional — override default retrieval count
#         conversation_history : list[dict], optional
#             Multi-turn history [{role, content}, …]

#         Returns
#         -------
#         GeneratorResponse with .answer, .sources, .input_tokens, etc.
#         """
#         self._ensure_built()
#         context = self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]
#         return self._generator.generate(question, context, conversation_history)

#     def stream_query(
#         self,
#         question: str,
#         top_k: int | None = None,
#         conversation_history: list | None = None,
#     ) -> Generator[str, None, None]:
#         """
#         Streaming version of query().  Yields text tokens as they arrive.

#         Usage
#         -----
#         for token in pipeline.stream_query("What is X?"):
#             print(token, end="", flush=True)
#         """
#         self._ensure_built()
#         context = self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]
#         yield from self._generator.stream(question, context, conversation_history)

#     def retrieve_only(self, question: str, top_k: int | None = None) -> RetrievedContext:
#         """
#         Return raw retrieved context without calling the LLM.
#         Useful for inspection, testing, or custom prompt assembly.
#         """
#         self._ensure_built()
#         return self._retriever.retrieve(question, top_k=top_k)  # type: ignore[union-attr]

#     # ── utils ────────────────────────────────────

#     def _ensure_built(self) -> None:
#         if self._retriever is None or self._vector_store is None:
#             raise RuntimeError(
#                 "Pipeline not built yet. Call pipeline.build('<directory>') first."
#             )

#     @property
#     def chunk_count(self) -> int:
#         return len(self._vector_store) if self._vector_store else 0

#     def __repr__(self) -> str:
#         return (
#             f"RAGPipeline(provider={self.config.generator.provider!r}, model={self.config.generator.active_model!r}, "
#             f"embedding={self.config.embedding.model_name!r}, "
#             f"chunks={self.chunk_count})"
#         )

"""
RAG Pipeline
Single entry point that wires together:
  DocumentLoader → TextChunker → Embedder → VectorStore → Retriever → Generator

Typical usage
-------------
    from rag.pipeline import RAGPipeline
    from config import RAGConfig

    cfg = RAGConfig()
    pipeline = RAGPipeline(cfg)
    pipeline.build("./my_documents") # index documents once

    response = pipeline.query("What is the refund policy?")
    print(response.answer)
    print("Sources:", response.sources)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator, List

from config import RAGConfig
from rag.chunker import TextChunker
from rag.embedder import BaseEmbedder, build_embedder
from rag.generator import BaseGenerator, GeneratorResponse, build_generator
from rag.loader import Document, DocumentLoader
from rag.preprocessor import Preprocessor
from rag.retriever import Retriever, RetrievedContext
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Orchestrates the full Retrieval-Augmented Generation pipeline.

    Parameters
    ----------
    config : RAGConfig
        Central configuration object (see config.py).
    """

    def __init__(self, config: RAGConfig) -> None:
        config.validate()
        self.config = config

        # Build components
        self._loader = DocumentLoader(
            supported_extensions=config.supported_extensions,
            recursive=config.recursive_directory_scan,
        )
        self._preprocessor = Preprocessor(
            output_format=getattr(config, 'preprocess_format', 'markdown'),
            min_content_length=getattr(config, 'min_content_length', 100),
        )
        self._chunker = TextChunker(
            strategy=config.chunker.strategy,
            chunk_size=config.chunker.chunk_size,
            chunk_overlap=config.chunker.chunk_overlap,
            min_chunk_size=config.chunker.min_chunk_size,
        )
        self._embedder: BaseEmbedder = build_embedder(config)
        self._vector_store: VectorStore | None = None # built in build()
        self._retriever: Retriever | None = None
        self._generator: BaseGenerator = build_generator(config)

    # ── indexing ────────────────────────────────

    def build(
        self,
        source: str | Path | List[str | Path],
        force_rebuild: bool = False,
    ) -> "RAGPipeline":
        """
        Index documents from a directory path or a list of file paths.

        If a saved index already exists at config.vector_store.persist_path
        it is loaded instead of rebuilt (pass force_rebuild=True to override).

        Parameters
        ----------
        source : str | Path | list
            A directory path OR a list of individual file paths.
        force_rebuild : bool
            Re-index even if a saved store exists.

        Returns
        -------
        self (for chaining)
        """
        persist_path = self.config.vector_store.persist_path

        # Re-use saved index if available
        if not force_rebuild and VectorStore.exists(persist_path):
            logger.info("Loading existing index from %s", persist_path)
            self._vector_store = VectorStore.load(
                persist_path=persist_path,
                dim=self._embedder.embedding_dim,
                index_type=self.config.vector_store.index_type,
                top_k=self.config.vector_store.top_k,
            )
        else:
            # Load documents
            if isinstance(source, (str, Path)):
                documents = self._loader.load_directory(source)
            else:
                documents = self._loader.load_files(source)

            if not documents:
                raise ValueError("No documents were loaded. Check the source path / extensions.")

            # Preprocess (clean + structure)
            documents = self._preprocessor.process(documents)

            # Chunk
            chunks = self._chunker.chunk_documents(documents)

            # Embed
            embeddings = self._embedder.embed_chunks(chunks)

            # Store
            self._vector_store = VectorStore(
                dim=self._embedder.embedding_dim,
                index_type=self.config.vector_store.index_type,
                persist_path=persist_path,
                top_k=self.config.vector_store.top_k,
            )
            self._vector_store.add(embeddings, chunks)
            self._vector_store.save()

        # Wire up retriever
        self._retriever = Retriever(
            embedder=self._embedder,
            vector_store=self._vector_store,
            top_k=self.config.vector_store.top_k,
        )
        logger.info("Pipeline ready — %d chunks indexed", len(self._vector_store))
        return self

    def add_documents(self, source: str | Path | List[str | Path]) -> None:
        """
        Incrementally add more documents to an already-built pipeline.
        The updated index is persisted automatically.
        """
        self._ensure_built()

        if isinstance(source, (str, Path)):
            documents = self._loader.load_directory(source)
        else:
            documents = self._loader.load_files(source)

        chunks = self._chunker.chunk_documents(documents)
        embeddings = self._embedder.embed_chunks(chunks)
        self._vector_store.add(embeddings, chunks) # type: ignore[union-attr]
        self._vector_store.save() # type: ignore[union-attr]
        logger.info("Added %d new chunks; total=%d", len(chunks), len(self._vector_store)) # type: ignore

    # ── querying ─────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int | None = None,
        conversation_history: list | None = None,
    ) -> GeneratorResponse:
        """
        Ask a question and get a grounded answer.

        Parameters
        ----------
        question : str
        top_k : int, optional — override default retrieval count
        conversation_history : list[dict], optional
            Multi-turn history [{role, content}, …]

        Returns
        -------
        GeneratorResponse with .answer, .sources, .input_tokens, etc.
        """
        self._ensure_built()
        context = self._retriever.retrieve(question, top_k=top_k) # type: ignore[union-attr]
        return self._generator.generate(question, context, conversation_history)

    def stream_query(
        self,
        question: str,
        top_k: int | None = None,
        conversation_history: list | None = None,
    ) -> Generator[str, None, None]:
        """
        Streaming version of query(). Yields text tokens as they arrive.

        Usage
        -----
        for token in pipeline.stream_query("What is X?"):
            print(token, end="", flush=True)
        """
        self._ensure_built()
        context = self._retriever.retrieve(question, top_k=top_k) # type: ignore[union-attr]
        yield from self._generator.stream(question, context, conversation_history)

    def retrieve_only(self, question: str, top_k: int | None = None) -> RetrievedContext:
        """
        Return raw retrieved context without calling the LLM.
        Useful for inspection, testing, or custom prompt assembly.
        """
        self._ensure_built()
        return self._retriever.retrieve(question, top_k=top_k) # type: ignore[union-attr]

    # ── utils ────────────────────────────────────

    def _ensure_built(self) -> None:
        if self._retriever is None or self._vector_store is None:
            raise RuntimeError(
                "Pipeline not built yet. Call pipeline.build('<directory>') first."
            )

    @property
    def chunk_count(self) -> int:
        return len(self._vector_store) if self._vector_store else 0

    def __repr__(self) -> str:
        return (
            f"RAGPipeline(provider={self.config.generator.provider!r}, model={self.config.generator.active_model!r}, "
            f"embedding={self.config.embedding.model_name!r}, "
            f"chunks={self.chunk_count})"
        )