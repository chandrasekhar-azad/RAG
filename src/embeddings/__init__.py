"""
Embeddings package for converting text chunks and queries into dense vector representations.
"""

from src.embeddings.embedder import (
    Embedder,
    embed_query,
    embed_texts,
    get_cached_query_embedding,
    get_embedding_model,
    is_sentence_transformers_available,
    put_cached_query_embedding,
)

__all__ = [
    "Embedder",
    "get_embedding_model",
    "is_sentence_transformers_available",
    "get_cached_query_embedding",
    "put_cached_query_embedding",
    "embed_texts",
    "embed_query",
]

