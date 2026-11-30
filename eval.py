# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Retrieval-only evaluation script using Hit@1, Hit@5, and MRR by difficulty.

Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src import config
from src.embedding import EmbeddingModel
from src.ingestion import load_documents
from src.retrieval import HybridRetriever, RetrievalMode
from src.utils import load_json, setup_logging, tokenize

logger = logging.getLogger(__name__)


class HashEmbedder:
    """Deterministic feature-hashing embedder for ultra-fast offline smoke tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode texts into deterministic hashed bag-of-words vectors."""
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


def is_relevant_chunk(chunk: dict[str, Any], item: dict[str, Any]) -> bool:
    """Check whether a retrieved chunk matches expected source and keywords.

    Args:
        chunk: Retrieved chunk dictionary.
        item: Evaluation question entry from data/eval_qa.json.

    Returns:
        True if expected_source matches (when given) and all expected_keywords appear.
    """
    expected_source = item.get("expected_source")
    if expected_source and chunk.get("source") != expected_source:
        return False

    text_lower = " ".join(str(chunk.get("text", "")).lower().split())
    keywords = [str(kw).lower() for kw in item.get("expected_keywords", [])]
    return bool(keywords) and all(kw in text_lower for kw in keywords)


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
def compute_metrics(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Evaluate Hit@1, Hit@5, and MRR overall and per difficulty bucket.

    Args:
        retriever: Built HybridRetriever instance.
        questions: List of evaluation question dicts.
        mode: Retrieval mode ('bm25', 'faiss', or 'hybrid').
        top_k: Cutoff rank for Hit@K and MRR (default 5).

    Returns:
        Mapping of bucket name ('Overall', 'Easy', 'Medium', 'Hard') to metric dicts.
    """
    buckets: dict[str, list[tuple[int, int, float]]] = {
        "Overall": [],
        "Easy": [],
        "Medium": [],
        "Hard": [],
    }

    for item in questions:
        results = retriever.retrieve_chunks(item["question"], top_k=top_k, mode=mode)
        first_hit_rank: int | None = None
        for rank, chunk in enumerate(results, start=1):
            if is_relevant_chunk(chunk, item):
                first_hit_rank = rank
                break

        hit_at_1 = 1 if first_hit_rank == 1 else 0
        hit_at_k = 1 if first_hit_rank is not None else 0
        rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

        buckets["Overall"].append((hit_at_1, hit_at_k, rr))
        difficulty = str(item.get("difficulty", "Medium"))
        if difficulty in buckets:
            buckets[difficulty].append((hit_at_1, hit_at_k, rr))

    summary: dict[str, dict[str, float]] = {}
    for bucket, rows in buckets.items():
        count = len(rows)
        if count == 0:
            summary[bucket] = {"count": 0.0, "hit@1": 0.0, "hit@5": 0.0, "mrr": 0.0}
            continue
        summary[bucket] = {
            "count": float(count),
            "hit@1": sum(r[0] for r in rows) / count,
            "hit@5": sum(r[1] for r in rows) / count,
            "mrr": sum(r[2] for r in rows) / count,
        }
    return summary


def log_report(label: str, metrics: dict[str, dict[str, float]]) -> None:
    """Log formatted Hit@1, Hit@5, and MRR breakdown for a retrieval method."""
    logger.info("Method: %s", label)
    for bucket in ("Easy", "Medium", "Hard", "Overall"):
        stats = metrics[bucket]
        logger.info(
            "  %-7s (n=%2d) | Hit@1: %.2f | Hit@5: %.2f | MRR: %.2f",
            bucket,
            int(stats["count"]),
            stats["hit@1"],
            stats["hit@5"],
            stats["mrr"],
        )


def main() -> None:
    """Run retrieval-only evaluation on synthetic soybean + distractor documents."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Retrieval-only RAG evaluation")
    parser.add_argument("--docs", default=str(config.DOCS_DIR), help="Synthetic PDF directory")
    parser.add_argument(
        "--qa-file",
        default=str(config.DOCS_DIR / "eval_qa.json"),
        help="Path to evaluation QA JSON",
    )
    parser.add_argument(
        "--offline",
        "--offline-hash",
        dest="offline",
        action="store_true",
        help="Use deterministic HashEmbedder instead of SentenceTransformer",
    )
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Disable CrossEncoder reranker during hybrid evaluation",
    )
    args = parser.parse_args()

    chunks = load_documents(docs_dir=args.docs)
    if not chunks:
        raise SystemExit(f"No chunks loaded from {args.docs}")

    qa_payload = load_json(Path(args.qa_file))
    questions = qa_payload["questions"] if isinstance(qa_payload, dict) else qa_payload

    embedder = HashEmbedder() if args.offline else EmbeddingModel()
    retriever = HybridRetriever(
        embedder=embedder,
        use_reranker=not args.offline and not args.no_reranker and config.USE_RERANKER,
    )
    retriever.build(chunks)

    logger.info("Evaluated %d chunks on %d questions (Quick Demo Version - retrieval-only)", len(chunks), len(questions))
    bm25_metrics = compute_metrics(retriever, questions, mode="bm25", top_k=5)
    hybrid_metrics = compute_metrics(retriever, questions, mode="hybrid", top_k=5)

    log_report("BM25 Only", bm25_metrics)
    log_report("BM25 + FAISS (Soybean Chatbot)", hybrid_metrics)


if __name__ == "__main__":
    main()
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
