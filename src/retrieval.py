# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Hybrid BM25 + FAISS retrieval with Reciprocal Rank Fusion and reranking."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Literal, Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src import config
from src.embedding import EmbeddingModel
from src.utils import load_json, save_json, tokenize

logger = logging.getLogger(__name__)
RetrievalMode = Literal["hybrid", "bm25", "faiss"]


class RetrievalError(RuntimeError):
    """Raised when index loading, saving, or retrieval fails."""


class EmbedderProtocol(Protocol):
    """Minimal interface expected from an embedding provider."""

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode text strings into float32 embeddings."""


class RerankerProtocol(Protocol):
    """Minimal interface expected from a cross-encoder reranker."""

    def predict(self, pairs: list[list[str]]) -> list[float] | np.ndarray:
        """Score query-passage pairs."""


def reciprocal_rank_fusion(
    bm25_order: list[int],
    vector_order: list[int],
    candidate_pool: int,
    bm25_weight: float = config.BM25_WEIGHT,
    vector_weight: float = config.VECTOR_WEIGHT,
    rrf_k: int = config.RRF_K,
) -> list[tuple[int, float]]:
    """Fuse BM25 and vector rank lists using weighted Reciprocal Rank Fusion.

    Args:
        bm25_order: Chunk indices ranked by BM25 descending.
        vector_order: Chunk indices ranked by FAISS similarity descending.
        candidate_pool: Default rank assigned when a candidate is absent from one list.
        bm25_weight: Weight applied to BM25 reciprocal rank.
        vector_weight: Weight applied to vector reciprocal rank.
        rrf_k: Smoothing constant for RRF.

    Returns:
        List of (chunk_index, rrf_score) tuples sorted by score descending.
    """
    candidates = list(dict.fromkeys(bm25_order + vector_order))
    bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order)}
    vec_ranks = {idx: rank for rank, idx in enumerate(vector_order)}

    scored: list[tuple[int, float]] = []
    for idx in candidates:
        b_rank = bm25_ranks.get(idx, candidate_pool)
        v_rank = vec_ranks.get(idx, candidate_pool)
        score = bm25_weight / (rrf_k + b_rank + 1) + vector_weight / (rrf_k + v_rank + 1)
        scored.append((idx, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


class HybridRetriever:
    """Combines BM25 lexical search, FAISS dense vector search, and optional reranking."""

    def __init__(
        self,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        index_path: Path = config.FAISS_INDEX_PATH,
        chunks_path: Path = config.CHUNKS_PATH,
        bm25_path: Path = config.BM25_PATH,
        embeddings_path: Path = config.EMBEDDINGS_PATH,
        use_reranker: bool = config.USE_RERANKER,
    ) -> None:
        """Initialize the retriever and storage paths.

        Args:
            embedder: Embedding model instance; defaults to EmbeddingModel.
            reranker: Optional pre-initialized cross-encoder reranker.
            index_path: File path for serialized FAISS index.
            chunks_path: File path for serialized chunk metadata JSON.
            bm25_path: File path for serialized BM25 index.
            embeddings_path: File path for numpy embedding matrix.
            use_reranker: Whether to apply cross-encoder reranking at query time.
        """
        self._embedder: EmbedderProtocol = embedder or EmbeddingModel()
        self._reranker: RerankerProtocol | None = reranker
        self._index_path = Path(index_path)
        self._chunks_path = Path(chunks_path)
        self._bm25_path = Path(bm25_path)
        self._embeddings_path = Path(embeddings_path)
        self._use_reranker = use_reranker

        self._chunks: list[dict[str, Any]] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index: faiss.Index | None = None
        self._bm25: BM25Okapi | None = None

    def _get_reranker(self) -> RerankerProtocol:
        """Lazy-load the cross-encoder reranker on first query."""
        if self._reranker is not None:
            return self._reranker

        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker model: %s", config.RERANKER_MODEL)
            self._reranker = CrossEncoder(config.RERANKER_MODEL)
            return self._reranker
        except Exception as exc:
            raise RetrievalError(
                f"Failed to load reranker model '{config.RERANKER_MODEL}': {exc}"
            ) from exc

    @property
    def chunk_count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    def is_ready(self) -> bool:
        """Return True when chunks and at least one search index are loaded."""
        return bool(self._chunks) and (
            self._faiss_index is not None or self._bm25 is not None
        )

    # QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
    def build(self, chunks: list[dict[str, Any]]) -> None:
        """Build BM25 and FAISS inner-product indices from document chunks.

        Args:
            chunks: List of chunk dictionaries containing a 'text' field.

        Raises:
            ValueError: If chunks is empty.
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        self._chunks = chunks
        texts = [chunk["text"] for chunk in chunks]

        tokenized_corpus = [tokenize(text) for text in texts]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built for %d chunks", len(texts))

        embeddings = self._embedder.encode(texts, normalize=True)
        self._embeddings = embeddings
        dim = int(embeddings.shape[1])

        # Normalized vectors turn inner product into exact cosine similarity.
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self._faiss_index = index
        logger.info("FAISS index built: dim=%d, total=%d", dim, index.ntotal)

    def save(self) -> None:
        """Persist chunks, FAISS index, BM25 index, and embeddings to disk.

        Raises:
            RetrievalError: If writing any index artifact fails.
        """
        if not self.is_ready():
            raise RetrievalError("Cannot save retriever before building or loading an index.")

        try:
            save_json(self._chunks, self._chunks_path)
            if self._bm25 is not None:
                self._bm25_path.parent.mkdir(parents=True, exist_ok=True)
                with self._bm25_path.open("wb") as handle:
                    pickle.dump(self._bm25, handle)
            if self._faiss_index is not None:
                self._index_path.parent.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self._faiss_index, str(self._index_path))
            if self._embeddings is not None:
                self._embeddings_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(self._embeddings_path, self._embeddings)
            logger.info("Saved index artifacts to %s", self._index_path.parent)
        except Exception as exc:
            raise RetrievalError(f"Failed to save retrieval artifacts: {exc}") from exc

    def load(self) -> bool:
        """Load persisted chunks and search indices from disk.

        Returns:
            True if artifacts exist and loaded cleanly; False if not yet built.

        Raises:
            RetrievalError: If persisted files exist but are corrupted or unreadable.
        """
        if not self._chunks_path.exists() or not self._index_path.exists():
            logger.info("Index files not found at %s", self._index_path)
            return False

        try:
            self._chunks = load_json(self._chunks_path)
            self._faiss_index = faiss.read_index(str(self._index_path))

            if self._bm25_path.exists():
                with self._bm25_path.open("rb") as handle:
                    self._bm25 = pickle.load(handle)

            if self._embeddings_path.exists():
                self._embeddings = np.load(self._embeddings_path)
        except Exception as exc:
            raise RetrievalError(f"Failed to load FAISS/index artifacts: {exc}") from exc

        logger.info("Loaded retriever with %d chunks", len(self._chunks))
        return True

    def retrieve_chunks(
        self,
        query: str,
        top_k: int = config.TOP_K,
        mode: RetrievalMode = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve top-k ranked chunk dictionaries with relevance scores.

        Args:
            query: Search query string.
            top_k: Number of top chunks to return.
            mode: Retrieval mode ('hybrid', 'bm25', or 'faiss').

        Returns:
            List of chunk dictionaries sorted by descending relevance score.

        Raises:
            ValueError: If top_k <= 0 or query is empty.
            RetrievalError: If the index is not ready or search fails.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if not self.is_ready():
            raise RetrievalError("Retriever index is not loaded or built.")

        total = len(self._chunks)
        pool_size = min(total, max(top_k, config.RERANK_TOP_K))

        bm25_order: list[int] = []
        bm25_scores_map: dict[int, float] = {}
        if mode in {"hybrid", "bm25"} and self._bm25 is not None:
            bm25_scores = self._bm25.get_scores(tokenize(query))
            bm25_order = np.argsort(-bm25_scores).tolist()[:pool_size]
            bm25_scores_map = {idx: float(bm25_scores[idx]) for idx in bm25_order}

        vector_order: list[int] = []
        vector_scores: dict[int, float] = {}
        if mode in {"hybrid", "faiss"} and self._faiss_index is not None:
            q_vec = self._embedder.encode([query], normalize=True)
            scores, indices = self._faiss_index.search(q_vec, pool_size)
            for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
                if idx >= 0:
                    vector_order.append(idx)
                    vector_scores[idx] = float(score)

        if mode == "bm25":
            fused = [(idx, bm25_scores_map[idx]) for idx in bm25_order]
        elif mode == "faiss":
            fused = [(idx, vector_scores[idx]) for idx in vector_order]
        else:
            fused = reciprocal_rank_fusion(
                bm25_order=bm25_order,
                vector_order=vector_order,
                candidate_pool=pool_size,
            )[:pool_size]

        if not fused:
            return []

        if self._use_reranker and mode == "hybrid":
            reranker = self._get_reranker()
            pairs = [[query, self._chunks[idx]["text"]] for idx, _ in fused]
            rerank_scores = reranker.predict(pairs)
            results: list[dict[str, Any]] = []
            for (idx, _), score in zip(fused, rerank_scores):
                chunk = dict(self._chunks[idx])
                chunk["score"] = float(score)
                results.append(chunk)
            results.sort(key=lambda item: item["score"], reverse=True)
            return results[:top_k]

        results = []
        for idx, score in fused[:top_k]:
            chunk = dict(self._chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> list[str]:
        """Retrieve the top-k most relevant chunk texts for a query.

        Args:
            query: Search query string.
            top_k: Maximum number of passages to return.

        Returns:
            List of retrieved chunk text strings ordered by relevance.
        """
        chunks = self.retrieve_chunks(query=query, top_k=top_k)
        return [chunk["text"] for chunk in chunks]


def retrieve(
    query: str,
    top_k: int = config.TOP_K,
    retriever: HybridRetriever | None = None,
) -> list[str]:
    """Convenience function to retrieve top-k text passages for a query.

    Args:
        query: Search query string.
        top_k: Maximum number of passages to return.
        retriever: Optional pre-loaded HybridRetriever instance.

    Returns:
        List of matching passage strings.
    """
    active = retriever or HybridRetriever()
    if not active.is_ready() and not active.load():
        raise RetrievalError("No retrieval index available. Run ingestion first.")
    return active.retrieve(query=query, top_k=top_k)
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
