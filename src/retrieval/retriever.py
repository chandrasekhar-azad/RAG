"""
Semantic and hybrid chunk retrieval (`src/retrieval/retriever.py`).
Combines FAISS similarity search with uniform timeline sampling for broad synthesis queries.
"""

import re
from typing import Any, Dict, List, Optional

from src.utils.helpers import DEFAULT_TOP_K, sample_chunks_uniformly
from src.vectordb.vector_store import TranscriptVectorStore


def is_synthesis_query(text: str) -> bool:
    """Detects whether a user prompt asks for high-level video synthesis/application vs a narrow fact."""
    q = re.sub(r"[^\w\s]", " ", text).lower().strip()
    keywords = [
        "summary", "summarize", "overview", "chapter", "chapters", "breakdown",
        "thesis", "conclusion", "conclusions", "playbook", "takeaway", "takeaways",
        "what is this video about", "explain the video", "hardest idea", "complex",
        "advanced", "analogy", "analogies", "unstated assumptions", "assumptions",
        "caveats", "limitations", "implement", "practice", "actionable", "key formulas",
        "formulas", "terms", "all concepts", "outline", "recap", "synopsis",
        "step", "steps", "guide", "roadmap", "prerequisites", "tradeoffs", "trade-offs",
        "synthesize", "synthesizing",
    ]
    return any(kw in q for kw in keywords)


def clean_query_for_search(query: str) -> str:
    """Strips emojis and noise for cleaner semantic embedding vectors."""
    cleaned = re.sub(r"[\U00010000-\U0010ffff]|[\u2600-\u27ff]", "", query).strip()
    return cleaned if cleaned else query.strip()


def retrieve_relevant_chunks(
    vector_store: TranscriptVectorStore,
    query: str,
    chunks: Optional[List[Dict[str, Any]]] = None,
    top_k: int = DEFAULT_TOP_K,
    force_synthesis: bool = False,
) -> List[Dict[str, Any]]:
    """
    Retrieves the most relevant transcript chunks for a user query.
    For broad synthesis queries, merges uniform chronological timeline chunks with top semantic matches.
    """
    search_query = clean_query_for_search(query)
    all_chunks = chunks if chunks is not None else vector_store.chunks

    if (force_synthesis or is_synthesis_query(query)) and all_chunks:
        uniform_chunks = sample_chunks_uniformly(all_chunks, max_count=min(20, len(all_chunks)))
        search_hits = vector_store.search(search_query, top_k=top_k)
        chunk_map = {
            c.get("id", f"{c.get('start_time')}_{c.get('end_time')}"): c
            for c in uniform_chunks
        }
        for hit in search_hits:
            cid = hit.get("id", f"{hit.get('start_time')}_{hit.get('end_time')}")
            chunk_map[cid] = hit
        return sorted(chunk_map.values(), key=lambda c: float(c.get("start_time", 0)))

    return vector_store.search(search_query, top_k=top_k)


def build_rag_context(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Formats retrieved chunks into a clear, timestamp-annotated context block."""
    if not retrieved_chunks:
        return "No relevant transcript excerpts found."

    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        start = chunk.get("start_str", "00:00")
        end = chunk.get("end_str", "00:00")
        text = chunk.get("text", "").strip()
        score = chunk.get("similarity_score", 0.0)
        context_blocks.append(
            f"[Excerpt {i}] (Timestamp: {start} - {end} | Relevance: {score:.2f})\n{text}"
        )

    return "\n\n".join(context_blocks)


class Retriever:
    """Object-oriented retriever coordinating similarity search and context formatting."""

    def __init__(self, vector_store: TranscriptVectorStore, top_k: int = DEFAULT_TOP_K):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        force_synthesis: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieves relevant chunks using similarity search (and timeline sampling when needed)."""
        k = top_k if top_k is not None else self.top_k
        return retrieve_relevant_chunks(
            vector_store=self.vector_store,
            query=query,
            chunks=self.vector_store.chunks,
            top_k=k,
            force_synthesis=force_synthesis,
        )

