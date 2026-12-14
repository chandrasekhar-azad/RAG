"""
Embedding model management and query embedding LRU caching (`src/embeddings/embedder.py`).
Features lazy-loading to eliminate startup penalty and avoid importing PyTorch until needed.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.utils.helpers import DEFAULT_EMBEDDING_MODEL, MAX_QUERY_CACHE_SIZE, logger

_CACHED_EMBEDDERS: Dict[str, Any] = {}
_QUERY_EMBEDDING_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def is_sentence_transformers_available() -> bool:
    """Checks if `sentence-transformers` can be imported."""
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    """
    Singleton dictionary loader for SentenceTransformer to avoid re-initializing
    and re-allocating memory across reruns and multi-model scenarios.
    Automatically detects and binds to GPU (CUDA) if available.
    """
    global _CACHED_EMBEDDERS
    if model_name not in _CACHED_EMBEDDERS:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. Please run `pip install sentence-transformers`."
            ) from e

        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

        try:
            embedder = SentenceTransformer(model_name, device=device, local_files_only=True)
        except Exception:
            embedder = SentenceTransformer(model_name, device=device)

        _CACHED_EMBEDDERS[model_name] = embedder
        logger.info("Initialized SentenceTransformer '%s' on device '%s'.", model_name, device)

    return _CACHED_EMBEDDERS[model_name]


def get_cached_query_embedding(model_name: str, query: str) -> Optional[np.ndarray]:
    """Retrieve cached query embedding if present."""
    return _QUERY_EMBEDDING_CACHE.get((model_name, query.strip()))


def put_cached_query_embedding(model_name: str, query: str, embedding: np.ndarray) -> None:
    """Store query embedding in LRU cache."""
    key = (model_name, query.strip())
    if len(_QUERY_EMBEDDING_CACHE) >= MAX_QUERY_CACHE_SIZE:
        _QUERY_EMBEDDING_CACHE.pop(next(iter(_QUERY_EMBEDDING_CACHE)))
    _QUERY_EMBEDDING_CACHE[key] = embedding


def embed_texts(
    texts: List[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> np.ndarray:
    """Converts a batch of text strings into normalized float32 embedding vectors."""
    model = get_embedding_model(model_name)
    raw_embs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(raw_embs, dtype=np.float32)


def embed_query(
    query: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Converts a query string into a normalized float32 vector with LRU cache lookup."""
    clean_query = query.strip()
    cached = get_cached_query_embedding(model_name, clean_query)
    if cached is not None:
        return cached

    model = get_embedding_model(model_name)
    raw_q = model.encode(
        [clean_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    q_emb = np.ascontiguousarray(raw_q, dtype=np.float32)
    put_cached_query_embedding(model_name, clean_query, q_emb)
    return q_emb


class Embedder:
    """Object-oriented embedder interface for encoding chunks and queries."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size

    def encode_chunks(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of text chunks into normalized dense vectors."""
        return embed_texts(texts, model_name=self.model_name, batch_size=self.batch_size)

    def encode_query(self, query: str) -> np.ndarray:
        """Encodes a single search query with LRU caching."""
        return embed_query(query, model_name=self.model_name)

