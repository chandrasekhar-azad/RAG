"""
Vector database operations using FAISS (`src/vectordb/vector_store.py`).
Supports batch L2-normalized indexing, cosine similarity search, and NumPy fallback.
"""

from typing import Any, Dict, List, Optional
import numpy as np

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from src.embeddings.embedder import embed_query, embed_texts
from src.utils.helpers import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIMENSION, logger


class TranscriptVectorStore:
    """
    Stores chunk embeddings in a FAISS index with inner-product cosine similarity.
    Maintains chunk metadata mapping for instant retrieval.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.dimension: int = EMBEDDING_DIMENSION

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Embeds the transcript chunks in optimized batches and constructs the FAISS index.
        """
        if not chunks:
            self.clear()
            return

        self.chunks = list(chunks)
        texts = [c["text"] for c in self.chunks]
        self.embeddings = embed_texts(texts, model_name=self.model_name, batch_size=32)
        self.dimension = int(self.embeddings.shape[1])

        if FAISS_AVAILABLE:
            try:
                index = faiss.IndexFlatIP(self.dimension)
                index.add(self.embeddings)
                self.faiss_index = index
            except Exception:
                self.faiss_index = None
        else:
            self.faiss_index = None

        logger.info("Indexed %d chunks into vector store (FAISS=%s).", len(self.chunks), bool(self.faiss_index))

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Performs semantic vector similarity search against the stored transcript chunks.
        Returns list of matching chunks sorted by relevance, with similarity scores.
        """
        if not self.chunks or self.embeddings is None:
            return []

        top_k = min(top_k, len(self.chunks))
        if top_k <= 0:
            return []

        q_emb = embed_query(query, model_name=self.model_name)
        results: List[Dict[str, Any]] = []

        if FAISS_AVAILABLE and self.faiss_index is not None:
            distances, indices = self.faiss_index.search(q_emb, top_k)
            for dist, idx in zip(distances[0], indices[0]):
                if 0 <= idx < len(self.chunks):
                    chunk_copy = dict(self.chunks[idx])
                    chunk_copy["similarity_score"] = float(round(dist, 4))
                    results.append(chunk_copy)
        else:
            sims = np.dot(self.embeddings, q_emb[0])
            top_indices = np.argsort(sims)[::-1][:top_k]
            for idx in top_indices:
                chunk_copy = dict(self.chunks[idx])
                chunk_copy["similarity_score"] = float(round(sims[idx], 4))
                results.append(chunk_copy)

        return results

    def clear(self) -> None:
        """Resets and clears the vector store."""
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None


VectorStore = TranscriptVectorStore

