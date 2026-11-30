# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Unit tests for FAISS + BM25 hybrid retrieval, MockLLM fallback, and error handling."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.embedding import EmbeddingModel, EmbeddingModelError
from src.generation import GenerationError, MistralGenerator, MockLLM, RAGPipeline
from src.retrieval import HybridRetriever, RetrievalError
from src.utils import tokenize


class _FakeEmbedder:
    """Deterministic local embedder avoiding network model downloads during tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                matrix[row, bucket] += 1.0
            if normalize:
                norm = np.linalg.norm(matrix[row])
                if norm > 0:
                    matrix[row] /= norm
        return matrix


def _sample_chunks() -> list[dict[str, object]]:
    return [
        {
            "text": "Soybean seed rate is 75 kg/ha at 45 cm row spacing.",
            "source": "seeding.pdf",
            "chunk_id": 0,
        },
        {
            "text": "Yellow Mosaic Virus is spread by whiteflies and causes leaf mottling.",
            "source": "diseases.pdf",
            "chunk_id": 1,
        },
        {
            "text": "Basal fertilizer recommendation for soybean is 20:60:20 NPK per hectare.",
            "source": "fertilizer.pdf",
            "chunk_id": 2,
        },
    ]


def test_build_save_load_and_retrieve(tmp_path: Path) -> None:
    paths = {
        "index_path": tmp_path / "faiss.index",
        "chunks_path": tmp_path / "chunks.json",
        "bm25_path": tmp_path / "bm25.pkl",
        "embeddings_path": tmp_path / "embeddings.npy",
    }
    retriever = HybridRetriever(embedder=_FakeEmbedder(), use_reranker=False, **paths)
    retriever.build(_sample_chunks())
    retriever.save()

    reloaded = HybridRetriever(embedder=_FakeEmbedder(), use_reranker=False, **paths)
    assert reloaded.load() is True
    assert reloaded.is_ready() is True

    results = reloaded.retrieve("Yellow Mosaic Virus whiteflies leaf mottling", top_k=2)
    assert isinstance(results, list)
    assert len(results) == 2
    assert "Yellow Mosaic Virus" in results[0]


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
def test_load_missing_index_returns_false(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        index_path=tmp_path / "missing.index",
        chunks_path=tmp_path / "missing.json",
        bm25_path=tmp_path / "missing.pkl",
        embeddings_path=tmp_path / "missing.npy",
        use_reranker=False,
    )
    assert retriever.load() is False


def test_load_corrupted_faiss_index_raises_retrieval_error(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.json"
    index_path = tmp_path / "corrupt.index"
    chunks_path.write_text('[{"text": "sample", "source": "a.pdf", "chunk_id": 0}]', encoding="utf-8")
    index_path.write_bytes(b"not-a-valid-faiss-index")

    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        index_path=index_path,
        chunks_path=chunks_path,
        bm25_path=tmp_path / "bm25.pkl",
        embeddings_path=tmp_path / "embeddings.npy",
        use_reranker=False,
    )
    with pytest.raises(RetrievalError):
        retriever.load()


def test_retrieve_without_ready_index_raises_retrieval_error(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        index_path=tmp_path / "none.index",
        chunks_path=tmp_path / "none.json",
        use_reranker=False,
    )
    with pytest.raises(RetrievalError):
        retriever.retrieve("seed rate", top_k=2)


def test_embedding_model_load_failure_raises_error() -> None:
    model = EmbeddingModel(model_name="nonexistent/invalid-local-model-path-xyz")
    with pytest.raises(EmbeddingModelError):
        model.encode(["test query"])


def test_mock_llm_pipeline_returns_top_chunks_without_ollama() -> None:
    retriever = HybridRetriever(embedder=_FakeEmbedder(), use_reranker=False)
    retriever.build(_sample_chunks())
    pipeline = RAGPipeline(retriever=retriever, mock_llm=MockLLM(), use_mock_llm=True)

    response = pipeline.answer("What is the soybean seed rate?", top_k=2)
    assert response["found"] is True
    assert response["mode"] == "mock"
    assert response["answer"].startswith("Based on retrieved soybean documents:")
    assert " + " in response["answer"]


def test_pipeline_falls_back_to_mock_llm_when_ollama_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = HybridRetriever(embedder=_FakeEmbedder(), use_reranker=False)
    retriever.build(_sample_chunks())
    generator = MistralGenerator()

    def _fail_generate(_: str) -> str:
        raise GenerationError("Ollama unavailable")

    monkeypatch.setattr(generator, "generate", _fail_generate)
    pipeline = RAGPipeline(retriever=retriever, generator=generator, use_mock_llm=False)

    response = pipeline.answer("What is the fertilizer NPK ratio?", top_k=2)
    assert response["found"] is True
    assert response["mode"] == "mock_fallback"
    assert response["answer"].startswith("Based on retrieved soybean documents:")
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
