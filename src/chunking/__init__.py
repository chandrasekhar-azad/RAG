"""
Text chunking package for splitting transcripts into timestamp-preserving chunks.
"""

from src.chunking.chunker import TextChunker, chunk_transcript

__all__ = ["TextChunker", "chunk_transcript"]
