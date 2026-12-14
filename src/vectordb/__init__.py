"""
Vector database package for managing FAISS indices and similarity search operations.
"""

from src.vectordb.vector_store import (
    FAISS_AVAILABLE,
    TranscriptVectorStore,
    VectorStore,
)

__all__ = [
    "TranscriptVectorStore",
    "VectorStore",
    "FAISS_AVAILABLE",
]

