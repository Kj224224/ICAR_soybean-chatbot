# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Configuration constants for the Quick Demo Version agricultural RAG prototype.

Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DOCS_DIR: Path = Path(os.getenv("DOCS_DIR", str(BASE_DIR / "data")))
VECTOR_STORE_DIR: Path = Path(os.getenv("VECTOR_STORE_DIR", str(BASE_DIR / "vector_store")))
LOG_DIR: Path = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))

FAISS_INDEX_PATH: Path = Path(
    os.getenv("FAISS_INDEX_PATH", str(VECTOR_STORE_DIR / "faiss.index"))
)
CHUNKS_PATH: Path = Path(os.getenv("CHUNKS_PATH", str(VECTOR_STORE_DIR / "chunks.json")))
BM25_PATH: Path = Path(os.getenv("BM25_PATH", str(VECTOR_STORE_DIR / "bm25.pkl")))
EMBEDDINGS_PATH: Path = Path(
    os.getenv("EMBEDDINGS_PATH", str(VECTOR_STORE_DIR / "embeddings.npy"))
)

# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
USE_MOCK_LLM: bool = os.getenv("USE_MOCK_LLM", "true").lower() == "true"
MODEL_NAME: str = os.getenv("MODEL_NAME", "mistral")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
USE_RERANKER: bool = os.getenv("USE_RERANKER", "true").lower() == "true"

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "80"))

TOP_K: int = int(os.getenv("TOP_K", "5"))
RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "15"))
BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.4"))
VECTOR_WEIGHT: float = float(os.getenv("VECTOR_WEIGHT", "0.6"))
RRF_K: int = 60
MIN_SCORE_THRESHOLD: float = float(os.getenv("MIN_SCORE_THRESHOLD", "-8.58"))

LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_TOP_P: float = float(os.getenv("LLM_TOP_P", "0.85"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
LLM_CONTEXT_WINDOW: int = int(os.getenv("LLM_CONTEXT_WINDOW", "4096"))
LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))

NOT_FOUND_MESSAGE: str = (
    "No relevant information was found in the indexed agricultural documents. "
    "Please consult an agronomist or local agricultural extension center."
)
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
