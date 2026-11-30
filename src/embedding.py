# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Dense vector embedding generation using SentenceTransformers."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src import config

logger = logging.getLogger(__name__)


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model fails to load or encode text."""


class EmbeddingModel:
    """Lazy-loading wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        """Initialize the embedding wrapper.

        Args:
            model_name: HuggingFace or local SentenceTransformer model identifier.
        """
        self.model_name = model_name
        self._model: Any = None

    # QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
    def load(self) -> Any:
        """Load the SentenceTransformer model on first use.

        Returns:
            Loaded SentenceTransformer instance.

        Raises:
            EmbeddingModelError: If importing or loading the model fails.
        """
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            return self._model
        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to load embedding model '{self.model_name}': {exc}"
            ) from exc

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode a list of strings into float32 dense embeddings.

        Args:
            texts: Non-empty list of input strings to embed.
            normalize: Whether to L2-normalize vectors for cosine similarity via IP.

        Returns:
            2D float32 numpy array of shape (len(texts), embedding_dim).

        Raises:
            ValueError: If texts is empty.
            EmbeddingModelError: If model inference fails.
        """
        if not texts:
            raise ValueError("Cannot encode an empty list of texts.")

        model = self.load()
        try:
            vectors = model.encode(
                texts,
                show_progress_bar=len(texts) > 50,
                normalize_embeddings=normalize,
            )
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise EmbeddingModelError(f"Embedding generation failed: {exc}") from exc
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
