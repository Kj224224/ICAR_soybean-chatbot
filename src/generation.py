# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Prompt construction, MockLLM demo mode, and Mistral-7B answer generation.

Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from src import config
from src.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an agricultural knowledge assistant.

STRICT RULES:
1. Answer ONLY using the CONTEXT provided.
2. Do NOT add external facts or assumptions.
3. Give clear, practical, step-by-step recommendations.
4. If the answer is not present in CONTEXT, respond ONLY with "NOT_FOUND".
"""


class GenerationError(RuntimeError):
    """Raised when the local LLM endpoint fails or returns an invalid response."""


def build_prompt(question: str, context_chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks and user question into a grounded RAG prompt.

    Args:
        question: User query string.
        context_chunks: Retrieved chunk dictionaries containing text and optional metadata.

    Returns:
        Formatted prompt string ready for Mistral-7B inference.
    """
    context_blocks: list[str] = []
    for idx, chunk in enumerate(context_chunks, start=1):
        source = chunk.get("source", "document")
        page = chunk.get("page")
        location = f"{source}, page {page}" if page else str(source)
        context_blocks.append(f"[{idx}] ({location})\n{chunk['text']}")

    context_text = "\n\n".join(context_blocks)
    return (
        f"{_SYSTEM_PROMPT}\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER:\n"
    )


class MockLLM:
    """Offline template generator returning the top retrieved chunks without an LLM."""

    def generate_from_chunks(self, context_chunks: list[dict[str, Any]]) -> str:
        """Synthesize a deterministic answer from the top two retrieved chunks.

        Args:
            context_chunks: Retrieved chunk dictionaries ordered by relevance.

        Returns:
            Template-formatted response combining top retrieved passages.
        """
        top_texts = [str(chunk.get("text", "")).strip() for chunk in context_chunks[:2]]
        non_empty = [text for text in top_texts if text]
        if not non_empty:
            return config.NOT_FOUND_MESSAGE
        return f"Based on retrieved soybean documents: {' + '.join(non_empty)}"


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
class MistralGenerator:
    """Client for generating RAG responses from a local Ollama Mistral-7B server."""

    def __init__(
        self,
        base_url: str = config.OLLAMA_BASE_URL,
        model_name: str = config.MODEL_NAME,
        temperature: float = config.LLM_TEMPERATURE,
        top_p: float = config.LLM_TOP_P,
        max_tokens: int = config.LLM_MAX_TOKENS,
        context_window: int = config.LLM_CONTEXT_WINDOW,
        timeout: int = config.LLM_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize Ollama generation settings.

        Args:
            base_url: Base URL of the running Ollama server.
            model_name: Ollama model tag (e.g., mistral or mistral:7b-instruct).
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            max_tokens: Maximum tokens to generate.
            context_window: Context window size passed to Ollama.
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        """Send a prompt to Ollama and return the generated text.

        Args:
            prompt: Complete prompt string.

        Returns:
            Trimmed model response string.

        Raises:
            GenerationError: If Ollama is unreachable, times out, or returns an error.
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_tokens,
                "num_ctx": self.context_window,
            },
        }

        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return str(data.get("response", "")).strip()
        except requests.exceptions.ConnectionError as exc:
            raise GenerationError(
                f"Cannot connect to Ollama at {self.base_url}. Ensure `ollama serve` is running."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise GenerationError("Ollama inference request timed out.") from exc
        except requests.exceptions.RequestException as exc:
            raise GenerationError(f"Ollama request failed: {exc}") from exc
        except ValueError as exc:
            raise GenerationError("Ollama returned non-JSON response.") from exc


class RAGPipeline:
    """End-to-end retrieval-augmented generation pipeline with MockLLM fallback."""

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: MistralGenerator | None = None,
        mock_llm: MockLLM | None = None,
        use_mock_llm: bool = config.USE_MOCK_LLM,
        min_score_threshold: float = config.MIN_SCORE_THRESHOLD,
    ) -> None:
        """Initialize pipeline dependencies.

        Args:
            retriever: Ready HybridRetriever instance.
            generator: Optional MistralGenerator instance for live LLM inference.
            mock_llm: Optional MockLLM instance for offline mode.
            use_mock_llm: If True, skip Ollama and respond with MockLLM.
            min_score_threshold: Minimum relevance score to attempt generation.
        """
        self.retriever = retriever
        self.generator = generator or MistralGenerator()
        self.mock_llm = mock_llm or MockLLM()
        self.use_mock_llm = use_mock_llm
        self.min_score_threshold = min_score_threshold

    def answer(
        self,
        question: str,
        top_k: int = config.TOP_K,
    ) -> dict[str, Any]:
        """Retrieve relevant context and generate a grounded or mock answer.

        Args:
            question: User question string.
            top_k: Number of chunks to retrieve.

        Returns:
            Dictionary with answer, found flag, mode, sources, and chunks_used.
        """
        chunks = self.retriever.retrieve_chunks(query=question, top_k=top_k)
        if not chunks or chunks[0].get("score", 0.0) < self.min_score_threshold:
            return {
                "answer": config.NOT_FOUND_MESSAGE,
                "found": False,
                "mode": "mock" if self.use_mock_llm else "mistral",
                "sources": [],
                "chunks_used": 0,
            }

        sources = sorted({str(chunk.get("source", "")) for chunk in chunks if chunk.get("source")})
        if self.use_mock_llm:
            return {
                "answer": self.mock_llm.generate_from_chunks(chunks),
                "found": True,
                "mode": "mock",
                "sources": sources,
                "chunks_used": len(chunks),
            }

        prompt = build_prompt(question=question, context_chunks=chunks)
        try:
            raw_answer = self.generator.generate(prompt)
        except GenerationError as exc:
            logger.warning("Mistral/Ollama unavailable (%s); falling back to MockLLM.", exc)
            return {
                "answer": self.mock_llm.generate_from_chunks(chunks),
                "found": True,
                "mode": "mock_fallback",
                "sources": sources,
                "chunks_used": len(chunks),
            }

        if "NOT_FOUND" in raw_answer.upper() or len(raw_answer) < 10:
            return {
                "answer": config.NOT_FOUND_MESSAGE,
                "found": False,
                "mode": "mistral",
                "sources": [],
                "chunks_used": 0,
            }

        return {
            "answer": raw_answer,
            "found": True,
            "mode": "mistral",
            "sources": sources,
            "chunks_used": len(chunks),
        }
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
