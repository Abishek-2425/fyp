"""Multilingual text embedding module for semantic retrieval."""

import os
import threading
from typing import List, Optional, Protocol, Union

import numpy as np

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DEVICE = "cpu"


class BaseEmbeddingService:
    """Abstract base class for embedding services."""

    dimension: int
    model_name: str

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of text strings into normalized vectors."""
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a normalized 2D vector (1, dimension)."""
        raise NotImplementedError


class SentenceTransformerEmbeddingService(BaseEmbeddingService):
    """Production embedding service powered by sentence-transformers."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = (
            model_name or os.getenv("EMBEDDING_MODEL_NAME") or DEFAULT_MODEL_NAME
        )
        self.device = device or os.getenv("EMBEDDING_DEVICE") or DEFAULT_DEVICE

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            # Retrieve dimension reliably across sentence-transformers versions
            if hasattr(self._model, "get_embedding_dimension"):
                self.dimension = int(self._model.get_embedding_dimension())
            elif hasattr(self._model, "get_sentence_embedding_dimension"):
                self.dimension = int(self._model.get_sentence_embedding_dimension())
            else:
                sample = self._model.encode(["test"])
                self.dimension = int(sample.shape[-1])
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load sentence-transformers model '{self.model_name}' on device '{self.device}'. "
                f"Ensure sentence-transformers is installed and the model is downloaded or accessible. Error: {exc}"
            ) from exc

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of text strings into L2-normalized float32 vectors."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        clean_texts = []
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"Expected string at index {i}, got {type(text).__name__}"
                )
            stripped = text.strip()
            if not stripped:
                raise ValueError(
                    f"Text at index {i} is empty or whitespace-only, which cannot be meaningfully embedded."
                )
            clean_texts.append(stripped)

        raw_vectors = self._model.encode(
            clean_texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        vectors = np.asarray(raw_vectors, dtype=np.float32)
        if len(vectors.shape) == 1:
            vectors = np.expand_dims(vectors, axis=0)

        # Validate finite values
        if np.isnan(vectors).any() or np.isinf(vectors).any():
            raise ValueError("Generated embeddings contain NaN or infinite values.")

        if vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {vectors.shape[-1]}"
            )

        # Enforce exact L2 normalization
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query into an L2-normalized 2D vector (1, dimension)."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        vectors = self.embed_texts([query])
        return vectors


class MockEmbeddingService(BaseEmbeddingService):
    """Deterministic, fast mock embedding service for offline unit tests."""

    def __init__(
        self,
        dimension: int = 128,
        model_name: str = "mock-multilingual-minilm",
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate deterministic L2-normalized vectors based on word token hashing."""
        import hashlib

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Text at index {row_idx} is empty or invalid for embedding."
                )

            words = text.strip().split()
            for word in words:
                clean_word = word.lower().strip(".,!?;:\"'()[]{}»«।॥")
                if not clean_word:
                    continue
                # Hash word to a specific dimension
                h = int(hashlib.md5(clean_word.encode("utf-8")).hexdigest(), 16)
                dim_idx = h % self.dimension
                vectors[row_idx, dim_idx] += 1.0

            norm = float(np.linalg.norm(vectors[row_idx]))
            if norm > 0:
                vectors[row_idx] = vectors[row_idx] / norm
            else:
                vectors[row_idx, 0] = 1.0

        if np.isnan(vectors).any() or np.isinf(vectors).any():
            raise ValueError("Generated mock embeddings contain NaN or Inf values.")

        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed query using deterministic mock embedding."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        return self.embed_texts([query])


_service_lock = threading.RLock()
_global_embedding_service: Optional[BaseEmbeddingService] = None


def get_embedding_service(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    force_reload: bool = False,
) -> BaseEmbeddingService:
    """Singleton getter for the application's embedding service."""
    global _global_embedding_service
    with _service_lock:
        if _global_embedding_service is None or force_reload:
            _global_embedding_service = SentenceTransformerEmbeddingService(
                model_name=model_name,
                device=device,
            )
        return _global_embedding_service


def set_embedding_service(service: BaseEmbeddingService) -> None:
    """Set the global embedding service instance (useful for dependency injection in tests)."""
    global _global_embedding_service
    with _service_lock:
        _global_embedding_service = service
