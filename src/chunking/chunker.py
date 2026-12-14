"""
Timestamp-preserving linear-time text chunker (`src/chunking/chunker.py`).
Splits transcript entries into semantically coherent overlapping chunks with exact start/end timestamps.
"""

from typing import Any, Dict, List

from src.utils.helpers import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    format_timestamp,
    get_youtube_timestamp_url,
    logger,
)


def chunk_transcript(
    entries: List[Dict[str, Any]],
    video_id: str,
    target_chunk_words: int = DEFAULT_CHUNK_SIZE,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Chunks a list of transcript entries into semantically coherent segments
    while maintaining exact start and end timestamps.
    Optimized with precomputed snippet word counts to execute in linear time.
    """
    if not entries:
        return []

    snippet_word_counts = [len(e.get("text", "").split()) for e in entries]
    total_words = sum(snippet_word_counts)

    if total_words <= target_chunk_words:
        first = entries[0]
        last = entries[-1]
        full_text = " ".join(e["text"] for e in entries)
        return [{
            "chunk_id": 0,
            "text": full_text,
            "start_time": first["start"],
            "end_time": last["end"],
            "start_str": format_timestamp(first["start"]),
            "end_str": format_timestamp(last["end"]),
            "video_id": video_id,
            "youtube_link": get_youtube_timestamp_url(video_id, first["start"]),
            "word_count": total_words,
        }]

    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    i = 0
    n = len(entries)

    while i < n:
        current_words = 0
        chunk_snippets = []
        j = i

        while j < n and current_words < target_chunk_words:
            snippet = entries[j]
            current_words += snippet_word_counts[j]
            chunk_snippets.append(snippet)
            j += 1

        if not chunk_snippets:
            break

        first_entry = chunk_snippets[0]
        last_entry = chunk_snippets[-1]
        chunk_text = " ".join(s["text"] for s in chunk_snippets).strip()

        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_time": first_entry["start"],
            "end_time": last_entry["end"],
            "start_str": format_timestamp(first_entry["start"]),
            "end_str": format_timestamp(last_entry["end"]),
            "video_id": video_id,
            "youtube_link": get_youtube_timestamp_url(video_id, first_entry["start"]),
            "word_count": current_words,
        })
        chunk_id += 1

        if j >= n:
            break

        overlap_counted = 0
        step_idx = j
        while step_idx > i + 1:
            step_idx -= 1
            overlap_counted += snippet_word_counts[step_idx]
            if overlap_counted >= overlap_words:
                break

        i = max(i + 1, step_idx)

    logger.info("Chunked %d entries into %d chunks for video %s.", len(entries), len(chunks), video_id)
    return chunks


class TextChunker:
    """Object-oriented chunker wrapping `chunk_transcript`."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, entries: List[Dict[str, Any]], video_id: str) -> List[Dict[str, Any]]:
        """Splits transcript entries into overlapping timestamped chunks."""
        return chunk_transcript(
            entries=entries,
            video_id=video_id,
            target_chunk_words=self.chunk_size,
            overlap_words=self.chunk_overlap,
        )
