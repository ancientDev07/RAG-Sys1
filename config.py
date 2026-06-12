# """
# RAG System Configuration
# Centralised settings — override via env vars or pass directly to pipeline.

# Provider options
# ----------------
#   provider = "claude"   → uses Anthropic API (requires ANTHROPIC_API_KEY)
#   provider = "ollama"   → uses local Ollama server (no API key needed)
#   provider = "openai"   → any OpenAI-compatible endpoint (LM Studio, vLLM, etc.)
# """
# import os
# from dataclasses import dataclass, field
# from typing import Literal


# @dataclass
# class EmbeddingConfig:
#     model_name: str = "all-MiniLM-L6-v2"       # fast, lightweight, great for RAG
#     batch_size: int = 64
#     device: str = "cpu"                          # 'cuda' if GPU available


# @dataclass
# class ChunkerConfig:
#     strategy: Literal["fixed", "sentence", "recursive"] = "recursive"
#     chunk_size: int = 512
#     chunk_overlap: int = 64
#     min_chunk_size: int = 50


# @dataclass
# class VectorStoreConfig:
#     index_type: Literal["flat", "hnsw"] = "hnsw"
#     persist_path: str = "./rag_index"
#     top_k: int = 5


# @dataclass
# class GeneratorConfig:
#     # ── Provider selection ──────────────────────────────────────────────────
#     provider: Literal["claude", "ollama", "openai"] = "ollama"

#     # ── Shared ──────────────────────────────────────────────────────────────
#     max_tokens: int = 1024
#     temperature: float = 0.2
#     system_prompt: str = (
#         "You are a helpful assistant. Answer the user's question using ONLY "
#         "the provided context. If the answer is not in the context, say "
#         "'I don't have enough information in the provided documents to answer that.' "
#         "Be concise, accurate, and cite the source document when possible."
#     )

#     # ── Claude (provider = "claude") ────────────────────────────────────────
#     claude_model: str = "claude-sonnet-4-20250514"

#     # ── Ollama (provider = "ollama") ────────────────────────────────────────
#     # Pull sizes: gemma3:1b (815MB)  gemma3:4b (3.3GB)
#     #             gemma3:12b (8GB)   gemma3:27b (17GB)
#     ollama_model: str = "gemma4:latest"
#     ollama_base_url: str = "http://localhost:11434"

#     # ── OpenAI-compatible (provider = "openai") ─────────────────────────────
#     # Works with: OpenAI, LM Studio, vLLM, Groq, Together, etc.
#     openai_model: str = "gpt-4o-mini"
#     openai_base_url: str = "https://api.openai.com/v1"   # override for local servers

#     @property
#     def active_model(self) -> str:
#         """Convenience: return the model name for the active provider."""
#         return {
#             "claude": self.claude_model,
#             "ollama": self.ollama_model,
#             "openai": self.openai_model,
#         }[self.provider]


# @dataclass
# class RAGConfig:
#     embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
#     chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
#     vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
#     generator: GeneratorConfig = field(default_factory=GeneratorConfig)

#     supported_extensions: tuple = (".txt", ".pdf", ".docx", ".md", ".csv", ".json")
#     recursive_directory_scan: bool = True

#     # API keys (read from env; only required for the active provider)
#     anthropic_api_key: str = field(
#         default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
#     )
#     openai_api_key: str = field(
#         default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
#     )

#     def validate(self):
#         p = self.generator.provider
#         if p == "claude" and not self.anthropic_api_key:
#             raise ValueError(
#                 "provider='claude' requires ANTHROPIC_API_KEY. "
#                 "Set it as an env var or switch to provider='ollama'."
#             )
#         if p == "openai" and not self.openai_api_key:
#             raise ValueError(
#                 "provider='openai' requires OPENAI_API_KEY. "
#                 "Set it as an env var."
#             )
#         # Ollama needs no API key — just a running server
#         return self


# """
# RAG System Configuration
# Centralised settings — override via env vars or pass directly to pipeline.

# Provider options
# ----------------
#   provider = "claude"   → uses Anthropic API (requires ANTHROPIC_API_KEY)
#   provider = "ollama"   → uses local Ollama server (no API key needed)
#   provider = "openai"   → any OpenAI-compatible endpoint (LM Studio, vLLM, etc.)
# """
# import os
# from dataclasses import dataclass, field
# from typing import Literal


# @dataclass
# class EmbeddingConfig:
#     model_name: str = "nomic-embed-text"       # fast, lightweight, great for RAG
#     batch_size: int = 64
#     device: str = "cpu"                          # 'cuda' if GPU available


# @dataclass
# class ChunkerConfig:
#     strategy: Literal["fixed", "sentence", "recursive"] = "recursive"
#     chunk_size: int = 512
#     chunk_overlap: int = 64
#     min_chunk_size: int = 50


# @dataclass
# class VectorStoreConfig:
#     index_type: Literal["flat", "hnsw"] = "hnsw"
#     persist_path: str = "./rag_index"
#     top_k: int = 5


# @dataclass
# class GeneratorConfig:
#     # ── Provider selection ──────────────────────────────────────────────────
#     provider: Literal["claude", "ollama", "openai"] = "ollama"

#     # ── Shared ──────────────────────────────────────────────────────────────
#     max_tokens: int = 1024
#     temperature: float = 0.2
#     system_prompt: str = (
#         "You are a helpful assistant. Answer the user's question using ONLY "
#         "the provided context. If the answer is not in the context, say "
#         "'I don't have enough information in the provided documents to answer that.' "
#         "Be concise, accurate, and cite the source document when possible."
#     )

#     # ── Claude (provider = "claude") ────────────────────────────────────────
#     claude_model: str = "claude-sonnet-4-20250514"

#     # ── Ollama (provider = "ollama") ────────────────────────────────────────
#     # Pull sizes: gemma3:1b (815MB)  gemma3:4b (3.3GB)
#     #             gemma3:12b (8GB)   gemma3:27b (17GB)
#     ollama_model: str = "gemma3:4b"
#     ollama_base_url: str = "http://localhost:11434"

#     # ── OpenAI-compatible (provider = "openai") ─────────────────────────────
#     # Works with: OpenAI, LM Studio, vLLM, Groq, Together, etc.
#     openai_model: str = "gpt-4o-mini"
#     openai_base_url: str = "https://api.openai.com/v1"   # override for local servers

#     @property
#     def active_model(self) -> str:
#         """Convenience: return the model name for the active provider."""
#         return {
#             "claude": self.claude_model,
#             "ollama": self.ollama_model,
#             "openai": self.openai_model,
#         }[self.provider]


# @dataclass
# class RAGConfig:
#     embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
#     chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
#     vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
#     generator: GeneratorConfig = field(default_factory=GeneratorConfig)

#     supported_extensions: tuple = (".txt", ".pdf", ".docx", ".md", ".csv", ".json")

#     # Preprocessing
#     preprocess_format: str = "markdown"   # "markdown" | "json" | "plain"
#     min_content_length: int = 100         # discard docs shorter than this after cleaning
#     recursive_directory_scan: bool = True

#     # API keys (read from env; only required for the active provider)
#     anthropic_api_key: str = field(
#         default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
#     )
#     openai_api_key: str = field(
#         default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
#     )

#     def validate(self):
#         p = self.generator.provider
#         if p == "claude" and not self.anthropic_api_key:
#             raise ValueError(
#                 "provider='claude' requires ANTHROPIC_API_KEY. "
#                 "Set it as an env var or switch to provider='ollama'."
#             )
#         if p == "openai" and not self.openai_api_key:
#             raise ValueError(
#                 "provider='openai' requires OPENAI_API_KEY. "
#                 "Set it as an env var."
#             )
#         # Ollama needs no API key — just a running server
#         return self


"""
RAG System Configuration
Centralised settings — override via env vars or pass directly to pipeline.

Provider options
----------------
  provider = "claude" → uses Anthropic API (requires ANTHROPIC_API_KEY)
  provider = "ollama" → uses local Ollama server (no API key needed)
  provider = "openai" → any OpenAI-compatible endpoint (LM Studio, vLLM, etc.)
"""
import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class EmbeddingConfig:
    # ── Provider selection ──────────────────────────────────────────────────
    # "ollama" → uses Ollama server (NO HuggingFace needed)
    # "fastembed" → uses Qdrant CDN (NO HuggingFace needed)
    # "sentence_transformers"→ uses HuggingFace (optional token)
    provider: str = "ollama"

    # ── Ollama embedding models (provider = "ollama") ───────────────────────
    # Pull first: ollama pull nomic-embed-text
    # Options: nomic-embed-text (768d) | mxbai-embed-large (1024d) | all-minilm (384d)
    ollama_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"

    # ── FastEmbed models (provider = "fastembed") ───────────────────────────
    # Auto-downloads from Qdrant CDN on first use — no HF account
    # Options: BAAI/bge-small-en-v1.5 (384d) | BAAI/bge-base-en-v1.5 (768d)
    model_name: str = "BAAI/bge-small-en-v1.5"

    # ── sentence-transformers (provider = "sentence_transformers") ──────────
    batch_size: int = 64
    device: str = "cpu" # "cuda" if GPU available


@dataclass
class ChunkerConfig:
    strategy: Literal["fixed", "sentence", "recursive"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_size: int = 50


@dataclass
class VectorStoreConfig:
    index_type: Literal["flat", "hnsw"] = "hnsw"
    persist_path: str = "./rag_index"
    top_k: int = 5


@dataclass
class GeneratorConfig:
    # ── Provider selection ──────────────────────────────────────────────────
    provider: Literal["claude", "ollama", "openai"] = "ollama"

    # ── Shared ──────────────────────────────────────────────────────────────
    # max_tokens: int = 1024
    temperature: float = 0.2
    max_tokens: int = 4096
    system_prompt: str = (
        "You are an expert technical assistant specializing in power plant chemistry and engineering. "
        "Answer the user's question in detail using the provided context. "
        "Explain concepts thoroughly, include relevant values, thresholds, procedures, and recommendations found in the context. "
        "Structure your answer with clear sections when appropriate. "
        "Cite the source document and page when referencing specific information. "
        "If the answer is not in the context, say 'I don't have enough information in the provided documents to answer that.'"
    )


    # ── Claude (provider = "claude") ────────────────────────────────────────
    claude_model: str = "claude-sonnet-4-20250514"

    # ── Ollama (provider = "ollama") ────────────────────────────────────────
    # Pull sizes: gemma3:1b (815MB) gemma3:4b (3.3GB)
    # gemma3:12b (8GB) gemma3:27b (17GB)
    ollama_model: str = "gemma3:4b"
    ollama_base_url: str = "http://localhost:11434"

    # ── OpenAI-compatible (provider = "openai") ─────────────────────────────
    # Works with: OpenAI, LM Studio, vLLM, Groq, Together, etc.
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1" # override for local servers

    @property
    def active_model(self) -> str:
        """Convenience: return the model name for the active provider."""
        return {
            "claude": self.claude_model,
            "ollama": self.ollama_model,
            "openai": self.openai_model,
        }[self.provider]


@dataclass
class RAGConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)

    supported_extensions: tuple = (".txt", ".pdf", ".docx", ".md", ".csv", ".json")

    # Preprocessing
    preprocess_format: str = "markdown" # "markdown" | "json" | "plain"
    min_content_length: int = 100 # discard docs shorter than this after cleaning
    recursive_directory_scan: bool = True

    # API keys (read from env; only required for the active provider)
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )

    def validate(self):
        p = self.generator.provider
        if p == "claude" and not self.anthropic_api_key:
            raise ValueError(
                "provider='claude' requires ANTHROPIC_API_KEY. "
                "Set it as an env var or switch to provider='ollama'."
            )
        if p == "openai" and not self.openai_api_key:
            raise ValueError(
                "provider='openai' requires OPENAI_API_KEY. "
                "Set it as an env var."
            )
        # Ollama needs no API key — just a running server
        return self