"""
Helper functions and common utilities:
- Configuration loader for `config.yaml`
- Application logger writing to `logs/app.log`
- YouTube URL & timestamp formatters
- JSON parsing and uniform chunk sampling helpers
- Multi-format session exporters (Markdown, Text, JSON, Interactive HTML)
- Custom UI styling
"""

import html
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

# ── Project Paths ─────────────────────────────────────────────────────────────
UTILS_DIR = Path(__file__).resolve().parent
SRC_DIR = UTILS_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE_PATH = LOGS_DIR / "app.log"
CHAT_HISTORY_DIR = PROJECT_ROOT / "history"

# ── Default Configuration Fallback ────────────────────────────────────────────
DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "AskMyVideo",
        "engine_version": "2026.11-gemini-fast",
    },
    "llm": {
        "provider": "gemini",
        "default_model": "gemini-flash-lite-latest",
        "temperature": 0.2,
        "known_working_models": [
            "gemini-flash-lite-latest",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-flash-latest",
            "gemini-3.8-flash",
        ],
        "model_aliases": {
            "gemini-flash": "gemini-flash-lite-latest",
            "gemini-flash-lite": "gemini-flash-lite-latest",
            "gemini-2.5-flash": "gemini-flash-lite-latest",
            "gemini-2.0-flash": "gemini-flash-lite-latest",
            "gemini-1.5-flash": "gemini-flash-lite-latest",
            "gemini-1.5-pro": "gemini-flash-lite-latest",
            "gemini-2.5-pro": "gemini-flash-lite-latest",
            "gemini-pro-latest": "gemini-flash-lite-latest",
            "gemini-pro": "gemini-flash-lite-latest",
        },
    },
    "embeddings": {
        "model_name": "all-MiniLM-L6-v2",
        "dimension": 384,
        "batch_size": 32,
        "max_query_cache_size": 256,
    },
    "chunking": {
        "chunk_size": 180,
        "chunk_overlap": 40,
    },
    "vectordb": {
        "provider": "faiss",
        "metric": "cosine",
        "normalize_l2": True,
    },
    "retrieval": {
        "top_k": 4,
        "uniform_sample_size": 24,
    },
    "ingestion": {
        "preferred_language": "en",
        "allow_whisper_fallback": True,
        "whisper_model_size": "tiny",
    },
    "logging": {
        "log_file": "logs/app.log",
        "level": "INFO",
    },
    "sample_videos": [
        {
            "title": "What is a Neural Network?",
            "author": "3Blue1Brown",
            "tag": "Deep Learning",
            "url": "https://www.youtube.com/watch?v=aircAruvnKk",
        },
        {
            "title": "State of GPT & LLMs",
            "author": "Andrej Karpathy",
            "tag": "LLM Architecture",
            "url": "https://www.youtube.com/watch?v=bZQun8Y4L2A",
        },
        {
            "title": "How Do Computers Work?",
            "author": "Veritasium",
            "tag": "Computer Science",
            "url": "https://www.youtube.com/watch?v=Q74Vd115s0s",
        },
    ],
}


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads configuration from `config.yaml` with safe fallback to defaults."""
    target_path = config_path or CONFIG_PATH
    config = dict(DEFAULT_CONFIG)
    if target_path.exists():
        try:
            import yaml

            with open(target_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(v, dict) and isinstance(config.get(k), dict):
                            merged = dict(config[k])
                            merged.update(v)
                            config[k] = merged
                        else:
                            config[k] = v
        except Exception:
            pass
    return config


CONFIG = load_config()

# ── Exported Configuration Constants ──────────────────────────────────────────
ENGINE_VERSION: str = CONFIG["project"]["engine_version"]
DEFAULT_MODEL: str = CONFIG["llm"]["default_model"]
KNOWN_WORKING_MODELS: List[str] = CONFIG["llm"]["known_working_models"]
MODEL_ALIASES: Dict[str, str] = CONFIG["llm"]["model_aliases"]

DEFAULT_EMBEDDING_MODEL: str = CONFIG["embeddings"]["model_name"]
EMBEDDING_DIMENSION: int = int(CONFIG["embeddings"]["dimension"])
MAX_QUERY_CACHE_SIZE: int = int(CONFIG["embeddings"]["max_query_cache_size"])

DEFAULT_CHUNK_SIZE: int = int(CONFIG["chunking"]["chunk_size"])
DEFAULT_CHUNK_OVERLAP: int = int(CONFIG["chunking"]["chunk_overlap"])
DEFAULT_TOP_K: int = int(CONFIG["retrieval"]["top_k"])
SAMPLE_VIDEOS: List[Dict[str, str]] = CONFIG["sample_videos"]


# ── Logging Setup ─────────────────────────────────────────────────────────────
def get_logger(name: str = "rag_app") -> logging.Logger:
    """Configures and returns a logger writing to `logs/app.log` and stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception:
            pass

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        logger.propagate = False
    return logger


logger = get_logger()


# ── YouTube URL & Timestamp Helpers ───────────────────────────────────────────
def extract_video_id(url_or_id: str) -> Optional[str]:
    """
    Extract the 11-character YouTube video ID from various URL formats or raw ID.
    """
    if not url_or_id:
        return None
    url_or_id = url_or_id.strip()

    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", url_or_id):
        return url_or_id

    patterns = [
        r"(?:v=|\/v\/|embed\/|shorts\/|youtu\.be\/|\/e\/)([a-zA-Z0-9_-]{11})",
        r"[?&]v=([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)

    return None


def format_timestamp(seconds: float) -> str:
    """Formats a float number of seconds into standard MM:SS or HH:MM:SS format."""
    total_seconds = int(round(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_youtube_timestamp_url(video_id: str, seconds: float) -> str:
    """Constructs a direct jump link to a specific second in a YouTube video."""
    sec_int = max(0, int(seconds))
    return f"https://www.youtube.com/watch?v={video_id}&t={sec_int}s"


# ── Sampling & JSON Parsing Helpers ───────────────────────────────────────────
def sample_chunks_uniformly(chunks: List[Dict[str, Any]], max_count: int = 24) -> List[Dict[str, Any]]:
    """
    Uniformly samples chunks across the entire timeline of the video
    rather than truncating to only the first few minutes.
    """
    if not chunks:
        return []
    if len(chunks) <= max_count:
        return list(chunks)
    step = max(1, len(chunks) // max_count)
    return chunks[::step][:max_count]


def extract_json_payload(raw_text: str) -> Optional[Any]:
    """
    Extracts and parses JSON object or array from LLM response text,
    stripping markdown fences and surrounding commentary.
    """
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE)
    match = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    try:
        return json.loads(cleaned)
    except Exception:
        return None


# ── Multi-Format Export Utilities ─────────────────────────────────────────────
def export_to_markdown(
    video_metadata: Dict[str, Any],
    video_id: str,
    summary: Optional[str],
    chat_history: List[Dict[str, Any]],
) -> str:
    """Exports the video Q&A session into formatted GitHub-flavored Markdown."""
    title = video_metadata.get("title", f"YouTube Video ({video_id})")
    author = video_metadata.get("author_name", "Unknown Creator")
    url = f"https://www.youtube.com/watch?v={video_id}"
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = [
        f"# 🎬 YouTube Video Q&A Notes: {title}",
        f"**Channel / Author:** {author}  ",
        f"**Video URL:** [{url}]({url})  ",
        f"**Exported At:** {date_str}  \n",
        "---",
    ]

    if summary:
        md.extend([
            "## 📝 Video Summary",
            summary,
            "\n---",
        ])

    md.append("## 💬 Q&A Conversation History\n")

    if not chat_history:
        md.append("_No questions were asked during this session._")
    else:
        for idx, item in enumerate(chat_history, 1):
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "user":
                md.append(f"### ❓ Question {idx // 2 + 1}: {content}\n")
            elif role == "assistant":
                md.append(f"**💡 Answer:**\n\n{content}\n")
                sources = item.get("sources", [])
                if sources:
                    md.append("**📌 Retrieved Sources & Timestamps:**")
                    for s in sources:
                        start_str = s.get("start_str", "00:00")
                        yt_link = s.get("youtube_link", url)
                        score = s.get("similarity_score", 0.0)
                        text = s.get("text", "").replace("\n", " ")
                        md.append(f"- [[{start_str}]]({yt_link}) (Score: {score:.2f}): \"{text[:120]}...\"")
                    md.append("")
                md.append("---\n")

    return "\n".join(md)


def _clean_prompt_comments(text: str) -> str:
    """Strips prompt-echoing preambles and meta-commentary from generated answers."""
    if not text:
        return ""
    cleaned = text.strip()
    # Remove full introductory meta-commentary lines ending in a colon
    cleaned = re.sub(
        r"(?im)^(?:based on|according to)\s+the\s+(?:provided\s+)?(?:video\s+)?transcript(?:\s+excerpts)?[,\s]+here\s+(?:is|are)\s+[^\n]*:\s*\n*",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?im)^here\s+(?:is|are)\s+(?:a|an|the)\s+(?:structured|simple|step-by-step|comprehensive|concise|brief|grounded)[^\n]*:\s*\n*",
        "",
        cleaned,
    )
    # Remove leading clause like "Based on the provided video transcript excerpts, " and capitalize next character
    m = re.match(
        r"(?i)^(?:based on|according to)\s+the\s+(?:provided\s+)?(?:video\s+)?transcript(?:\s+excerpts)?,\s*(.+)",
        cleaned,
        flags=re.DOTALL,
    )
    if m:
        rest = m.group(1).strip()
        if rest:
            cleaned = rest[0].upper() + rest[1:]
        cleaned = re.sub(
            r"(?im)^\s*here\s+(?:is|are)\s+(?:a|an|the)\s+[^\n]*:\s*\n*",
            "",
            cleaned,
        )
    return cleaned.strip()


def export_to_text(
    video_metadata: Dict[str, Any],
    video_id: str,
    summary: Optional[str],
    chat_history: List[Dict[str, Any]],
) -> str:
    """Exports only the questions and generated answers into a clean plain text file."""
    blocks = []
    q_count = 1
    current_q: Optional[str] = None

    for item in chat_history:
        role = item.get("role", "user")
        content = item.get("content", "").strip()
        if role == "user":
            current_q = content
        elif role == "assistant":
            cleaned_a = _clean_prompt_comments(content)
            if current_q is not None:
                blocks.append(f"[Q{q_count}]: {current_q}\n[A{q_count}]:\n{cleaned_a}")
                current_q = None
            else:
                blocks.append(f"[A{q_count}]:\n{cleaned_a}")
            q_count += 1

    if current_q is not None:
        blocks.append(f"[Q{q_count}]: {current_q}")

    return "\n\n".join(blocks)


def export_exam_qa_to_text(exam_qa: Optional[Dict[str, Any]]) -> str:
    """Exports generated 2-mark and 8-mark exam questions and answers as clean plain text."""
    if not exam_qa:
        return ""

    blocks: List[str] = []
    two_mark = exam_qa.get("two_mark") or []
    eight_mark = exam_qa.get("eight_mark") or []

    if two_mark:
        blocks.append("=== 2-MARK QUESTIONS ===")
        for idx, item in enumerate(two_mark, 1):
            q = str(item.get("question", "")).strip()
            a = _clean_prompt_comments(str(item.get("answer", "")).strip())
            blocks.append(f"[Q{idx} - 2 Marks]: {q}\n[A{idx}]:\n{a}")

    if eight_mark:
        blocks.append("=== 8-MARK QUESTIONS ===")
        for idx, item in enumerate(eight_mark, 1):
            q = str(item.get("question", "")).strip()
            a = _clean_prompt_comments(str(item.get("answer", "")).strip())
            blocks.append(f"[Q{idx} - 8 Marks]: {q}\n[A{idx}]:\n{a}")

    return "\n\n".join(blocks)


def export_to_json(
    video_metadata: Dict[str, Any],
    video_id: str,
    summary: Optional[str],
    chat_history: List[Dict[str, Any]],
) -> str:
    """Exports the complete session data into a structured JSON string."""
    data = {
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "metadata": video_metadata,
        "exported_at": datetime.now().isoformat(),
        "summary": summary,
        "chat_history": chat_history,
    }
    return json.dumps(data, indent=2)


def export_to_interactive_html(
    video_metadata: Dict[str, Any],
    video_id: str,
    summary: Optional[str],
    chat_history: List[Dict[str, Any]],
    quiz_items: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Exports a standalone, styled dark-mode HTML study dossier."""
    title = html.escape(str(video_metadata.get("title", f"YouTube Video ({video_id})")))
    author = html.escape(str(video_metadata.get("author_name", "Unknown Creator")))
    url = f"https://www.youtube.com/watch?v={video_id}"
    date_str = datetime.now().strftime("%B %d, %Y - %H:%M")

    qa_html = []
    q_num = 1
    for item in chat_history:
        role = item.get("role", "user")
        raw_content = item.get("content", "")
        escaped_content = html.escape(raw_content).replace("\n", "<br>")
        if role == "user":
            qa_html.append(f"""
            <div class="qa-item">
                <div class="user-bubble">
                    <span class="user-badge">Question {q_num}</span>
                    <p class="user-text">{escaped_content}</p>
                </div>
            """)
            q_num += 1
        elif role == "assistant":
            sources_html = []
            for s in item.get("sources", []):
                t_str = html.escape(str(s.get("start_str", "00:00")))
                t_link = s.get("youtube_link", url)
                s_text = html.escape(str(s.get("text", "")[:130]))
                sources_html.append(f"""
                <a class="source-tag" href="{t_link}" target="_blank">
                    ▶ [{t_str}] <span style="opacity:0.8;">{s_text}...</span>
                </a>
                """)
            sources_block = f"<div class='sources-wrap'>{''.join(sources_html)}</div>" if sources_html else ""
            qa_html.append(f"""
                <div class="ai-bubble">
                    <span class="ai-badge">AskMyVideo Answer</span>
                    <div class="ai-text">{escaped_content}</div>
                    {sources_block}
                </div>
            </div>
            """)

    qa_section = "".join(qa_html) if qa_html else "<p style='color:#71717a;'>No Q&A recorded.</p>"

    summary_html = ""
    if summary:
        escaped_summary = html.escape(summary).replace("\n", "<br>")
        summary_html = f"""
        <div class="card">
            <h2 class="card-title">📝 Video Summary & Outline</h2>
            <div class="summary-body">{escaped_summary}</div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} · AskMyVideo Dossier</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #09090b;
            --surface: #121217;
            --surface-hover: #181820;
            --border: #22222c;
            --accent: #6366f1;
            --text-primary: #f4f4f5;
            --text-secondary: #a1a1aa;
            --text-muted: #71717a;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }}
        body {{ background: var(--bg); color: var(--text-primary); line-height: 1.6; padding: 2rem 1rem; }}
        .container {{ max-width: 860px; margin: 0 auto; }}
        .header {{ margin-bottom: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 1.5rem; }}
        .brand-badge {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(99,102,241,0.15); color: #818cf8; border: 1px solid rgba(99,102,241,0.3); font-size: 0.72rem; font-weight: 700; padding: 3px 9px; border-radius: 99px; margin-bottom: 0.7rem; }}
        .title {{ font-size: 1.6rem; font-weight: 700; color: #fff; margin-bottom: 0.4rem; }}
        .meta {{ font-size: 0.85rem; color: var(--text-muted); display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
        .meta a {{ color: #60a5fa; text-decoration: none; font-weight: 600; }}
        .meta a:hover {{ text-decoration: underline; }}
        .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; }}
        .card-title {{ font-size: 1.15rem; font-weight: 700; margin-bottom: 1rem; color: #e4e4e7; }}
        .summary-body {{ font-size: 0.92rem; color: var(--text-secondary); line-height: 1.7; }}
        .qa-item {{ margin-bottom: 1.5rem; }}
        .user-bubble {{ background: #1a1a24; border-left: 3px solid #818cf8; border-radius: 8px; padding: 0.9rem 1.1rem; margin-bottom: 0.6rem; }}
        .user-badge {{ font-size: 0.68rem; font-weight: 700; text-transform: uppercase; color: #818cf8; display: block; margin-bottom: 4px; }}
        .user-text {{ font-size: 0.94rem; font-weight: 600; color: #f4f4f5; }}
        .ai-bubble {{ background: #0f0f14; border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.2rem; }}
        .ai-badge {{ font-size: 0.68rem; font-weight: 700; text-transform: uppercase; color: #34d399; display: block; margin-bottom: 6px; }}
        .ai-text {{ font-size: 0.9rem; color: #d4d4d8; line-height: 1.65; }}
        .sources-wrap {{ margin-top: 0.8rem; display: flex; flex-direction: column; gap: 5px; }}
        .source-tag {{ background: #16161e; border: 1px solid #272736; border-radius: 6px; padding: 4px 8px; font-size: 0.75rem; color: #93c5fd; text-decoration: none; display: inline-block; }}
        .source-tag:hover {{ background: #20202e; }}
        footer {{ text-align: center; font-size: 0.75rem; color: var(--text-muted); margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border); }}
    </style>
</head>
<body>
    <div class="container">
        <header class="header">
            <div class="brand-badge">⚡ AskMyVideo Interactive Dossier</div>
            <h1 class="title">{title}</h1>
            <div class="meta">
                <span>👤 {author}</span>
                <span>•</span>
                <a href="{url}" target="_blank">🔗 Watch on YouTube</a>
                <span>•</span>
                <span>📅 {date_str}</span>
            </div>
        </header>

        {summary_html}

        <div class="card">
            <h2 class="card-title">💬 Grounded Q&A Transcripts</h2>
            {qa_section}
        </div>

        <footer>
            Generated by AskMyVideo · Powered by FAISS & Google Gemini
        </footer>
    </div>
</body>
</html>
"""


# ── Persistent Chat History Storage ───────────────────────────────────────────
def _sanitize_chat_id(chat_id: str) -> str:
    """Sanitizes chat_id so it is safe to use as a filename."""
    return re.sub(r"[^a-zA-Z0-9_-]", "", str(chat_id or "")).strip()


def _json_default(obj: Any) -> Any:
    """JSON serializer fallback for NumPy scalars and Path objects."""
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def generate_chat_id(video_id: str) -> str:
    """Generates a unique, filesystem-safe identifier for a chat session."""
    safe_vid = _sanitize_chat_id(video_id) or "video"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{safe_vid}_{stamp}_{uuid4().hex[:6]}"


def _extract_chat_preview(chat_history: List[Dict[str, Any]], fallback_title: str) -> str:
    """Extracts a concise preview string from the first user message in the chat."""
    for item in chat_history:
        if item.get("role") == "user":
            text = str(item.get("content", "")).strip().replace("\n", " ")
            if text:
                return text[:80] + ("…" if len(text) > 80 else "")
    return fallback_title


def save_chat_session(
    session_data: Dict[str, Any],
    history_dir: Optional[Path] = None,
) -> Optional[str]:
    """
    Persists a video Q&A chat session to disk as a JSON file.
    Returns the saved chat_id, or None if chat_history is empty.
    """
    chat_history = session_data.get("chat_history") or []
    if not chat_history:
        return None

    target_dir = history_dir or CHAT_HISTORY_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    video_id = str(session_data.get("video_id", "")).strip()
    chat_id = _sanitize_chat_id(session_data.get("chat_id", "")) or generate_chat_id(video_id)
    now_iso = datetime.now().isoformat()

    title = str(session_data.get("title") or f"YouTube Video ({video_id})").strip()
    author = str(session_data.get("author") or "Unknown Channel").strip()
    user_questions = sum(1 for m in chat_history if m.get("role") == "user")

    payload = {
        "chat_id": chat_id,
        "video_id": video_id,
        "url": session_data.get("url") or (f"https://www.youtube.com/watch?v={video_id}" if video_id else ""),
        "title": title,
        "author": author,
        "created_at": session_data.get("created_at") or now_iso,
        "updated_at": now_iso,
        "message_count": len(chat_history),
        "question_count": user_questions,
        "preview": _extract_chat_preview(chat_history, title),
        "chat_history": chat_history,
        "summary": session_data.get("summary", ""),
        "transcript_data": session_data.get("transcript_data"),
        "chunks": session_data.get("chunks", []),
        "quiz_data": session_data.get("quiz_data"),
        "concept_map_data": session_data.get("concept_map_data"),
        "exam_qa_data": session_data.get("exam_qa_data"),
    }

    target_path = target_dir / f"{chat_id}.json"
    tmp_path = target_dir / f"{chat_id}.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    os.replace(tmp_path, target_path)
    return chat_id


def list_chat_sessions(
    history_dir: Optional[Path] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Lists saved chat session summaries ordered from newest to oldest."""
    target_dir = history_dir or CHAT_HISTORY_DIR
    if not target_dir.exists():
        return []

    sessions: List[Dict[str, Any]] = []
    for path in target_dir.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or not data.get("chat_history"):
                continue
            sessions.append({
                "chat_id": data.get("chat_id", path.stem),
                "video_id": data.get("video_id", ""),
                "url": data.get("url", ""),
                "title": data.get("title", f"Video {data.get('video_id', '')}"),
                "author": data.get("author", "Unknown Channel"),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "message_count": int(data.get("message_count", len(data.get("chat_history", [])))),
                "question_count": int(
                    data.get(
                        "question_count",
                        sum(1 for m in data.get("chat_history", []) if m.get("role") == "user"),
                    )
                ),
                "preview": data.get("preview", ""),
            })
        except Exception as err:
            logger.warning("Skipping unreadable chat history file %s: %s", path.name, err)

    sessions.sort(key=lambda s: s.get("updated_at") or s.get("created_at") or "", reverse=True)
    return sessions[:limit]


def load_chat_session(
    chat_id: str,
    history_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Loads a full saved chat session by chat_id."""
    safe_id = _sanitize_chat_id(chat_id)
    if not safe_id:
        return None
    target_dir = history_dir or CHAT_HISTORY_DIR
    path = target_dir / f"{safe_id}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception as err:
        logger.error("Failed to load chat session %s: %s", safe_id, err)
        return None


def delete_chat_session(
    chat_id: str,
    history_dir: Optional[Path] = None,
) -> bool:
    """Deletes a saved chat session from disk."""
    safe_id = _sanitize_chat_id(chat_id)
    if not safe_id:
        return False
    target_dir = history_dir or CHAT_HISTORY_DIR
    path = target_dir / f"{safe_id}.json"
    if path.exists():
        path.unlink()
        return True
    return False


def clear_all_chat_sessions(history_dir: Optional[Path] = None) -> int:
    """Removes all saved chat session files and returns the count deleted."""
    target_dir = history_dir or CHAT_HISTORY_DIR
    if not target_dir.exists():
        return 0
    deleted = 0
    for path in target_dir.glob("*.json"):
        try:
            path.unlink()
            deleted += 1
        except Exception:
            pass
    return deleted


# ── Custom UI Design System CSS (Obsidian Emerald AI Studio Theme) ───────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

#MainMenu, footer { visibility: hidden; }

/* Subtle Ambient Mesh Background */
.stApp {
    background-color: #090e14;
    background-image:
        radial-gradient(circle at 15% 10%, rgba(0, 168, 132, 0.08), transparent 36%),
        radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.06), transparent 34%),
        radial-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 0);
    background-size: 100% 100%, 100% 100%, 28px 28px;
}

/* Custom Scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d131b; }
::-webkit-scrollbar-thumb { background: #263344; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #00a884; }

/* Sidebar Brand & Cards */
[data-testid="stSidebar"] {
    background-color: #0d131b !important;
    border-right: 1px solid #1e293b !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(135deg, rgba(0, 168, 132, 0.14), rgba(17, 24, 34, 0.95));
    padding: 0.75rem 0.95rem;
    margin: -0.5rem -0.5rem 0.9rem -0.5rem;
    border-radius: 12px;
    border: 1px solid rgba(0, 168, 132, 0.25);
}
.sidebar-brand-title {
    font-size: 1.04rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.02em;
}
.sidebar-badge {
    background: rgba(0, 168, 132, 0.18);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.35);
    font-size: 0.63rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 99px;
    margin-left: auto;
}
.sidebar-section-title {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #34d399;
    margin: 1rem 0 0.45rem 0;
}

.active-video-card {
    background: linear-gradient(145deg, #111a26, #152130);
    border: 1px solid #1e293b;
    border-left: 4px solid #00a884;
    border-radius: 10px;
    padding: 12px 13px;
    margin: 10px 0 12px 0;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
}
.active-video-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #f1f5f9;
    line-height: 1.35;
    margin-bottom: 5px;
}
.active-video-meta {
    font-size: 0.72rem;
    color: #94a3b8;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

/* Hero Welcome Card */
.chat-hero-container {
    max-width: 780px;
    margin: 1.4rem auto 1.3rem auto;
    text-align: center;
    background: linear-gradient(180deg, rgba(17, 24, 34, 0.95), rgba(13, 19, 27, 0.98));
    border: 1px solid #1e293b;
    border-bottom: 3px solid #00a884;
    border-radius: 18px;
    padding: 2.1rem 1.8rem 1.5rem 1.8rem;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.42), 0 0 40px rgba(0, 168, 132, 0.06);
}
.chat-hero-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 68px;
    height: 68px;
    border-radius: 20px;
    background: linear-gradient(135deg, #00a884, #0284c7);
    font-size: 2rem;
    color: #ffffff;
    margin-bottom: 0.95rem;
    box-shadow: 0 10px 26px rgba(0, 168, 132, 0.32);
}
.chat-hero-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #f8fafc;
    margin-bottom: 0.55rem;
}
.chat-hero-desc {
    font-size: 0.93rem;
    color: #94a3b8;
    line-height: 1.6;
    max-width: 610px;
    margin: 0 auto 0.6rem auto;
}

/* Top Workspace Header Banner */
.chat-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 0.85rem 1.15rem;
    background: linear-gradient(90deg, #111822 0%, #15212f 100%);
    border: 1px solid #1e293b;
    border-left: 4px solid #00a884;
    border-radius: 12px;
    margin-bottom: 0.85rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
}
.chat-topbar-info {
    display: flex;
    align-items: center;
    gap: 12px;
    overflow: hidden;
    flex-wrap: wrap;
}
.chat-topbar-badge {
    background: rgba(0, 168, 132, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.38);
    color: #34d399;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 99px;
    white-space: nowrap;
}
.chat-topbar-title {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 560px;
}

/* Modern Tabs */
[data-baseweb="tab-list"] {
    gap: 6px;
    background: #111822;
    padding: 5px 6px;
    border-radius: 12px;
    border: 1px solid #1e293b;
}
[data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 8px 14px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    color: #94a3b8 !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: rgba(0, 168, 132, 0.16) !important;
    color: #34d399 !important;
}

/* Chat Message Bubbles */
[data-testid="stChatMessage"] {
    padding: 0.9rem 1.05rem !important;
    border-radius: 14px !important;
    margin-bottom: 0.7rem !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #064e3b, #065f46) !important;
    border: 1px solid rgba(52, 211, 153, 0.3) !important;
    border-top-right-radius: 4px !important;
    margin-left: 10% !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: #111822 !important;
    border: 1px solid #1e293b !important;
    border-top-left-radius: 4px !important;
    margin-right: 6% !important;
}

/* Quoted Reply / Source Citation Card */
.source-box-card {
    background: #0d131b;
    border: 1px solid #1e293b;
    border-left: 4px solid #00a884;
    border-radius: 8px;
    padding: 10px 13px;
    margin: 6px 0;
    font-size: 0.79rem;
}
.source-box-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 5px;
}
.source-link-chip {
    color: #38bdf8 !important;
    text-decoration: none;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.77rem;
}
.source-link-chip:hover {
    color: #7dd3fc !important;
    text-decoration: underline;
}
.rel-meter-bg {
    width: 54px;
    height: 5px;
    background: #1e293b;
    border-radius: 99px;
    display: inline-block;
    overflow: hidden;
    vertical-align: middle;
    margin-left: 6px;
}
.rel-meter-fill {
    height: 100%;
    background: linear-gradient(90deg, #00a884, #38bdf8);
}

/* Studio Cards & Badges */
.feature-card, .quiz-card {
    background: #111822;
    border: 1px solid #1e293b;
    border-left: 4px solid #00a884;
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 0.85rem;
    transition: border-color 0.2s ease, transform 0.15s ease;
}
.feature-card:hover, .quiz-card:hover {
    border-color: #34d399;
}
.feature-badge {
    background: rgba(0, 168, 132, 0.16);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.35);
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 99px;
}
.quiz-question-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: #f8fafc;
    line-height: 1.45;
}

/* Concept Node Styling */
.concept-node-card {
    background: #111822;
    border: 1px solid #1e293b;
    border-top: 3px solid #00a884;
    border-radius: 12px;
    padding: 13px 14px;
    margin-bottom: 10px;
    transition: all 0.2s ease;
}
.concept-node-card:hover {
    border-color: #34d399;
    background: #151e2b;
    transform: translateY(-2px);
}
.concept-node-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
}
.concept-node-desc {
    font-size: 0.77rem;
    color: #94a3b8;
    line-height: 1.45;
    margin-bottom: 8px;
}
.concept-edge-pill {
    display: inline-block;
    font-size: 0.69rem;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 99px;
    padding: 1px 8px;
    margin: 2px 4px 2px 0;
}

/* Follow-up Reply Chips */
.followup-title {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #34d399;
    margin: 6px 0;
}

/* Highlight match in transcript */
mark.ts-hl {
    background: rgba(0, 168, 132, 0.3);
    color: #f8fafc;
    padding: 0 3px;
    border-radius: 4px;
}

/* Interactive Buttons & Inputs */
.stButton > button {
    border-radius: 10px;
    font-size: 0.82rem;
    font-weight: 600;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: #00a884;
    color: #34d399;
    transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00a884, #059669) !important;
    color: #04120d !important;
    border-color: #00a884 !important;
    font-weight: 700 !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #06cf9c, #10b981) !important;
    color: #04120d !important;
}
[data-testid="stChatInput"] {
    background: #111822 !important;
    border-radius: 16px !important;
}
"""


def apply_custom_css() -> None:
    """Injects custom design system CSS into the active Streamlit page."""
    import streamlit as st

    st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)

