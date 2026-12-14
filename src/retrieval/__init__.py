"""
Retrieval package for similarity search, synthesis query detection, and context formatting.
"""

from src.retrieval.retriever import (
    Retriever,
    build_rag_context,
    clean_query_for_search,
    is_synthesis_query,
    retrieve_relevant_chunks,
)

__all__ = [
    "Retriever",
    "is_synthesis_query",
    "clean_query_for_search",
    "retrieve_relevant_chunks",
    "build_rag_context",
]

