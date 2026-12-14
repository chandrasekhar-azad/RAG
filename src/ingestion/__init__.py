"""
Ingestion package for loading data from YouTube transcripts, Captions API, and Whisper fallback.
"""

from src.ingestion.loader import (
    TranscriptLoader,
    extract_video_id,
    fetch_transcript_from_captions,
    fetch_video_metadata,
    format_timestamp,
    get_available_languages,
    get_video_transcript,
    get_whisper_model,
    get_youtube_timestamp_url,
    transcribe_video_with_whisper,
)

__all__ = [
    "TranscriptLoader",
    "extract_video_id",
    "format_timestamp",
    "get_youtube_timestamp_url",
    "fetch_video_metadata",
    "get_available_languages",
    "fetch_transcript_from_captions",
    "get_whisper_model",
    "transcribe_video_with_whisper",
    "get_video_transcript",
]
