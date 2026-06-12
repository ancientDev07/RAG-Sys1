"""
Generator
Provider-agnostic answer generation.

Supported backends
------------------
  OllamaGenerator   — local Ollama server (Gemma 3, Llama, Mistral, …)
  ClaudeGenerator   — Anthropic API
  OpenAIGenerator   — OpenAI or any OpenAI-compatible endpoint (LM Studio, vLLM)

Factory
-------
  Use `build_generator(config)` to get the right instance automatically.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generator, List

from .retriever import RetrievedContext

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Shared response model
# ──────────────────────────────────────────────

@dataclass
class GeneratorResponse:
    answer: str
    sources: List[str]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    context_chunks: int = 0


# ──────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────

class BaseGenerator(ABC):
    """Common interface every provider must implement."""

    def _build_messages(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> List[dict]:
        context_block = context.format_context()
        user_message = (
            f"CONTEXT FROM DOCUMENTS:\n\n{context_block}\n\n"
            f"---\n\nQUESTION: {query}\n\n"
            f"Please answer the question based on the context above."
        )
        messages: List[dict] = list(conversation_history or [])
        messages.append({"role": "user", "content": user_message})
        return messages

    @abstractmethod
    def generate(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> GeneratorResponse: ...

    @abstractmethod
    def stream(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> Generator[str, None, None]: ...


# ──────────────────────────────────────────────
# Ollama backend  (Gemma 3, Llama, Mistral, …)
# ──────────────────────────────────────────────

class OllamaGenerator(BaseGenerator):
    """
    Calls a local Ollama server.

    Install Ollama:  https://ollama.com/download
    Pull a model:    ollama pull gemma3:4b

    Parameters
    ----------
    model : str
        Any model installed in your Ollama instance.
        Gemma 3 options: gemma3:1b  gemma3:4b  gemma3:12b  gemma3:27b
    base_url : str
        Ollama server URL (default: http://localhost:11434)
    system_prompt : str
    temperature : float
    """

    def __init__(
        self,
        model: str = "gemma4:latest",
        base_url: str = "http://localhost:11434",
        system_prompt: str = (
            "You are a helpful assistant. Answer the user's question using ONLY "
            "the provided context. If the answer is not in the context, say "
            "'I don't have enough information in the provided documents to answer that.' "
            "Be concise, accurate, and cite the source document when possible."
        ),
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = self._build_client()

    def _build_client(self):
        try:
            import ollama  # type: ignore
        except ImportError:
            raise ImportError(
                "Install the Ollama Python library:  pip install ollama\n"
                "Also make sure Ollama is running:    ollama serve\n"
                "And pull your model:                 ollama pull gemma3:4b"
            )
        return ollama.Client(host=self.base_url)

    # ── helpers ─────────────────────────────────

    def _ollama_messages(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None,
    ) -> List[dict]:
        """Prepend system message as a 'system' role (Ollama supports it)."""
        msgs = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self._build_messages(query, context, conversation_history))
        return msgs

    # ── single turn ──────────────────────────────

    def generate(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> GeneratorResponse:
        messages = self._ollama_messages(query, context, conversation_history)

        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )

        answer = response.message.content
        # Ollama returns token counts in response.eval_count / prompt_eval_count
        in_tok = getattr(response, "prompt_eval_count", 0) or 0
        out_tok = getattr(response, "eval_count", 0) or 0

        logger.info("Ollama (%s) — in_tokens=%d, out_tokens=%d", self.model, in_tok, out_tok)

        return GeneratorResponse(
            answer=answer,
            sources=context.sources,
            model=self.model,
            # input_tokens=in_tok,
            # output_tokens=out_tok,
            context_chunks=len(context.chunks),
        )

    # ── streaming ────────────────────────────────

    def stream(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> Generator[str, None, None]:
        messages = self._ollama_messages(query, context, conversation_history)

        for chunk in self._client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        ):
            token = chunk.message.content
            if token:
                yield token


# ──────────────────────────────────────────────
# Claude backend
# ──────────────────────────────────────────────

class ClaudeGenerator(BaseGenerator):
    """
    Calls the Anthropic Claude API.
    Requires ANTHROPIC_API_KEY environment variable.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        system_prompt: str = (
            "You are a helpful assistant. Answer the user's question using ONLY "
            "the provided context. If the answer is not in the context, say "
            "'I don't have enough information in the provided documents to answer that.' "
            "Be concise, accurate, and cite the source document when possible."
        ),
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = self._build_client(api_key)

    @staticmethod
    def _build_client(api_key: str):
        try:
            import anthropic  # type: ignore
        except ImportError:
            raise ImportError("Install anthropic SDK:  pip install anthropic")
        return anthropic.Anthropic(api_key=api_key)

    def generate(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> GeneratorResponse:
        messages = self._build_messages(query, context, conversation_history)

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.system_prompt,
            messages=messages,
        )

        answer = response.content[0].text
        usage = response.usage
        logger.info(
            "Claude (%s) — in_tokens=%d, out_tokens=%d",
            self.model, usage.input_tokens, usage.output_tokens,
        )

        return GeneratorResponse(
            answer=answer,
            sources=context.sources,
            model=self.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            context_chunks=len(context.chunks),
        )

    def stream(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> Generator[str, None, None]:
        messages = self._build_messages(query, context, conversation_history)

        with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.system_prompt,
            messages=messages,
        ) as s:
            yield from s.text_stream


# ──────────────────────────────────────────────
# OpenAI-compatible backend
# (OpenAI, LM Studio, vLLM, Groq, Together, …)
# ──────────────────────────────────────────────

class OpenAIGenerator(BaseGenerator):
    """
    Calls any OpenAI-compatible chat completions endpoint.

    Examples
    --------
    # OpenAI
    OpenAIGenerator(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini")

    # LM Studio (local)
    OpenAIGenerator(api_key="lm-studio", base_url="http://localhost:1234/v1",
                    model="lmstudio-community/gemma-3-4b-it")

    # Groq
    OpenAIGenerator(api_key=os.getenv("GROQ_API_KEY"),
                    base_url="https://api.groq.com/openai/v1",
                    model="llama-3.3-70b-versatile")
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        system_prompt: str = (
            "You are a helpful assistant. Answer the user's question using ONLY "
            "the provided context. If the answer is not in the context, say "
            "'I don't have enough information in the provided documents to answer that.' "
            "Be concise, accurate, and cite the source document when possible."
        ),
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = self._build_client(api_key, base_url)

    @staticmethod
    def _build_client(api_key: str, base_url: str):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError:
            raise ImportError("Install openai:  pip install openai")
        return OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> GeneratorResponse:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self._build_messages(query, context, conversation_history))

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        answer = response.choices[0].message.content or ""
        usage = response.usage
        in_tok = usage.prompt_tokens if usage else 0
        out_tok = usage.completion_tokens if usage else 0

        logger.info("OpenAI (%s) — in=%d, out=%d", self.model, in_tok, out_tok)

        return GeneratorResponse(
            answer=answer,
            sources=context.sources,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            context_chunks=len(context.chunks),
        )

    def stream(
        self,
        query: str,
        context: RetrievedContext,
        conversation_history: List[dict] | None = None,
    ) -> Generator[str, None, None]:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self._build_messages(query, context, conversation_history))

        with self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        ) as stream:
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────

def build_generator(config) -> BaseGenerator:
    """
    Return the correct generator for the active provider in *config*.

    Parameters
    ----------
    config : RAGConfig

    Returns
    -------
    OllamaGenerator | ClaudeGenerator | OpenAIGenerator
    """
    gc = config.generator
    p = gc.provider

    if p == "ollama":
        logger.info("Using Ollama provider — model=%s  url=%s", gc.ollama_model, gc.ollama_base_url)
        return OllamaGenerator(
            model=gc.ollama_model,
            base_url=gc.ollama_base_url,
            system_prompt=gc.system_prompt,
            temperature=gc.temperature,
            max_tokens=gc.max_tokens,
        )
    elif p == "claude":
        logger.info("Using Claude provider — model=%s", gc.claude_model)
        return ClaudeGenerator(
            api_key=config.anthropic_api_key,
            model=gc.claude_model,
            system_prompt=gc.system_prompt,
            temperature=gc.temperature,
            max_tokens=gc.max_tokens,
        )
    elif p == "openai":
        logger.info("Using OpenAI-compatible provider — model=%s  url=%s",
                    gc.openai_model, gc.openai_base_url)
        return OpenAIGenerator(
            api_key=config.openai_api_key,
            model=gc.openai_model,
            base_url=gc.openai_base_url,
            system_prompt=gc.system_prompt,
            temperature=gc.temperature,
            max_tokens=gc.max_tokens,
        )
    else:
        raise ValueError(f"Unknown provider: {p!r}. Choose 'ollama', 'claude', or 'openai'.")


# Legacy alias — keeps backward-compat with code that imported AnswerGenerator directly
AnswerGenerator = ClaudeGenerator
