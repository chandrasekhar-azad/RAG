"""
Data ingestion loader (`src/ingestion/loader.py`):
- Extracts YouTube video IDs and oEmbed metadata
- Loads official & auto-generated captions via `youtube-transcript-api`
- Automatically falls back to `yt-dlp` + `faster-whisper` local speech-to-text
- Caches loaded transcripts in memory for instant switching
"""

import json
import os
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound

from src.utils.helpers import (
    extract_video_id,
    format_timestamp,
    get_youtube_timestamp_url,
    logger,
)

# Register imageio-ffmpeg executable in PATH if installed
try:
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    if ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

_METADATA_CACHE: Dict[str, Dict[str, Any]] = {}
_TRANSCRIPT_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_WHISPER_MODELS: Dict[str, Any] = {}


def fetch_video_metadata(video_id: str) -> Dict[str, Any]:
    """
    Fetches video information (title, author, thumbnail) using the YouTube oEmbed API.
    """
    if video_id in _METADATA_CACHE:
        return dict(_METADATA_CACHE[video_id])

    oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
    metadata = {
        "title": f"YouTube Video ({video_id})",
        "author_name": "YouTube Creator",
        "thumbnail_url": f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
    }
    try:
        req = urllib.request.Request(
            oembed_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
            metadata["title"] = data.get("title", metadata["title"])
            metadata["author_name"] = data.get("author_name", metadata["author_name"])
            if "thumbnail_url" in data:
                metadata["thumbnail_url"] = data["thumbnail_url"]
    except Exception:
        pass

    _METADATA_CACHE[video_id] = metadata
    return dict(metadata)


def get_available_languages(video_id: str) -> List[Dict[str, Any]]:
    """
    Returns the list of available transcripts (languages, manual/auto-generated) for a video.
    """
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        results = []
        for t in transcript_list:
            results.append({
                "language_code": t.language_code,
                "language": t.language,
                "is_generated": t.is_generated,
            })
        return results
    except Exception:
        return []


def fetch_transcript_from_captions(
    video_id: str,
    preferred_lang: str = "en",
) -> Dict[str, Any]:
    """
    Extracts captions using `youtube-transcript-api`.
    Tries preferred language, then English variants, then any available language.
    """
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    selected_transcript = None
    all_available = []

    for t in transcript_list:
        all_available.append({
            "language_code": t.language_code,
            "language": t.language,
            "is_generated": t.is_generated,
        })

    candidates = [t for t in transcript_list if t.language_code == preferred_lang]
    if candidates:
        manual = [c for c in candidates if not c.is_generated]
        selected_transcript = manual[0] if manual else candidates[0]

    if not selected_transcript and preferred_lang != "en":
        candidates = [t for t in transcript_list if t.language_code.startswith("en")]
        if candidates:
            manual = [c for c in candidates if not c.is_generated]
            selected_transcript = manual[0] if manual else candidates[0]

    if not selected_transcript:
        for t in transcript_list:
            selected_transcript = t
            break

    if not selected_transcript:
        raise NoTranscriptFound(video_id, [preferred_lang], None)

    fetched_data = selected_transcript.fetch()
    snippets = fetched_data.snippets

    entries = []
    full_text_parts = []
    for s in snippets:
        clean_text = s.text.replace("\n", " ").strip()
        if not clean_text:
            continue
        start = float(s.start)
        duration = float(s.duration)
        end = start + duration
        entries.append({
            "text": clean_text,
            "start": start,
            "duration": duration,
            "end": end,
            "start_str": format_timestamp(start),
            "end_str": format_timestamp(end),
            "url": get_youtube_timestamp_url(video_id, start),
        })
        full_text_parts.append(clean_text)

    return {
        "video_id": video_id,
        "source": "YouTube Captions",
        "language": selected_transcript.language,
        "language_code": selected_transcript.language_code,
        "is_generated": selected_transcript.is_generated,
        "entries": entries,
        "full_text": " ".join(full_text_parts),
        "available_languages": all_available,
    }


def get_whisper_model(model_size: str = "tiny") -> Any:
    """
    Singleton cache for `faster-whisper` WhisperModel. Automatically detects CUDA/GPU.
    """
    global _WHISPER_MODELS
    if model_size not in _WHISPER_MODELS:
        from faster_whisper import WhisperModel

        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
        except Exception:
            device = "cpu"
            compute_type = "int8"
        _WHISPER_MODELS[model_size] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _WHISPER_MODELS[model_size]


def transcribe_video_with_whisper(
    video_id: str,
    model_size: str = "tiny",
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Fallback method when no captions exist:
    Downloads audio via `yt-dlp` and transcribes locally using `faster-whisper`.
    """
    import yt_dlp

    if progress_callback:
        progress_callback("Downloading audio track from YouTube...")

    temp_dir = tempfile.mkdtemp()
    audio_path = os.path.join(temp_dir, f"{video_id}.mp3")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(temp_dir, f"{video_id}.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "128",
        }],
        "quiet": True,
        "no_warnings": True,
    }

    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        if not os.path.exists(audio_path):
            files = [
                os.path.join(temp_dir, f)
                for f in os.listdir(temp_dir)
                if f.endswith((".mp3", ".m4a", ".webm", ".wav"))
            ]
            if files:
                audio_path = files[0]
            else:
                raise RuntimeError("Failed to extract audio track from video.")

        if progress_callback:
            progress_callback(f"Transcribing audio with faster-whisper ({model_size} model)...")

        model = get_whisper_model(model_size)
        segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True)

        entries = []
        full_text_parts = []
        for seg in segments:
            clean_text = seg.text.strip()
            if not clean_text:
                continue
            start = float(seg.start)
            end = float(seg.end)
            duration = end - start
            entries.append({
                "text": clean_text,
                "start": start,
                "duration": duration,
                "end": end,
                "start_str": format_timestamp(start),
                "end_str": format_timestamp(end),
                "url": get_youtube_timestamp_url(video_id, start),
            })
            full_text_parts.append(clean_text)

        return {
            "video_id": video_id,
            "source": f"faster-whisper ({model_size})",
            "language": info.language,
            "language_code": info.language,
            "is_generated": True,
            "entries": entries,
            "full_text": " ".join(full_text_parts),
            "available_languages": [
                {"language_code": info.language, "language": info.language, "is_generated": True}
            ],
        }
    finally:
        try:
            for f in os.listdir(temp_dir):
                os.remove(os.path.join(temp_dir, f))
            os.rmdir(temp_dir)
        except Exception:
            pass


def get_video_transcript(
    url_or_id: str,
    preferred_lang: str = "en",
    allow_whisper_fallback: bool = True,
    whisper_model_size: str = "tiny",
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Main entry point for transcript loading:
    Extracts video ID, attempts YouTube Captions API first, and falls back to `faster-whisper`.
    """
    video_id = extract_video_id(url_or_id)
    if not video_id:
        raise ValueError(f"Invalid YouTube URL or ID: '{url_or_id}'. Please check the link.")

    cache_key = (video_id, preferred_lang)
    if cache_key in _TRANSCRIPT_CACHE:
        logger.info("Loaded transcript for video %s (%s) from in-memory cache.", video_id, preferred_lang)
        if progress_callback:
            progress_callback("Loaded transcript from in-memory cache.")
        return dict(_TRANSCRIPT_CACHE[cache_key])

    logger.info("Fetching metadata and transcript for video_id=%s (lang=%s)", video_id, preferred_lang)
    if progress_callback:
        progress_callback("Retrieving video metadata...")
    metadata = fetch_video_metadata(video_id)

    try:
        if progress_callback:
            progress_callback("Extracting video captions via YouTube Transcript API...")
        result = fetch_transcript_from_captions(video_id, preferred_lang=preferred_lang)
        result["metadata"] = metadata
        _TRANSCRIPT_CACHE[cache_key] = result
        logger.info("Extracted %d caption segments for video %s.", len(result.get("entries", [])), video_id)
        return result
    except Exception as caption_err:
        if not allow_whisper_fallback:
            logger.error("Caption extraction failed for %s and Whisper fallback disabled: %s", video_id, caption_err)
            raise RuntimeError(
                f"No captions found for this video ({caption_err}). Whisper fallback is disabled."
            ) from caption_err

        logger.warning("No official captions for %s. Falling back to faster-whisper.", video_id)
        if progress_callback:
            progress_callback("No official captions found. Running faster-whisper fallback...")
        result = transcribe_video_with_whisper(
            video_id,
            model_size=whisper_model_size,
            progress_callback=progress_callback,
        )
        result["metadata"] = metadata
        _TRANSCRIPT_CACHE[cache_key] = result
        return result


class TranscriptLoader:
    """Object-oriented loader interface for ingesting YouTube video transcripts."""

    def __init__(
        self,
        preferred_lang: str = "en",
        allow_whisper_fallback: bool = True,
        whisper_model_size: str = "tiny",
    ):
        self.preferred_lang = preferred_lang
        self.allow_whisper_fallback = allow_whisper_fallback
        self.whisper_model_size = whisper_model_size

    def load(self, url_or_id: str, progress_callback: Optional[Any] = None) -> Dict[str, Any]:
        """Loads transcript data and metadata for the given YouTube URL or video ID."""
        return get_video_transcript(
            url_or_id=url_or_id,
            preferred_lang=self.preferred_lang,
            allow_whisper_fallback=self.allow_whisper_fallback,
            whisper_model_size=self.whisper_model_size,
            progress_callback=progress_callback,
        )

