"""
API endpoints and UI route controllers (`src/api/routes.py`).
Provides both programmatic REST/service route handlers and Streamlit workspace view routes.
"""

import html
import os
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

from src.chunking.chunker import chunk_transcript
from src.ingestion.loader import extract_video_id, get_video_transcript
from src.llm.llm_client import RAGEngine
from src.prompts.prompt_templates import PALETTE_MAP
from src.retrieval.retriever import retrieve_relevant_chunks
from src.utils.helpers import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
    ENGINE_VERSION,
    KNOWN_WORKING_MODELS,
    SAMPLE_VIDEOS,
    clear_all_chat_sessions,
    delete_chat_session,
    export_exam_qa_to_text,
    export_to_interactive_html,
    export_to_json,
    export_to_markdown,
    export_to_text,
    generate_chat_id,
    list_chat_sessions,
    load_chat_session,
    logger,
    save_chat_session,
)
from src.vectordb.vector_store import TranscriptVectorStore

# ══════════════════════════════════════════════════════════════════════════════
# 1. Programmatic API Endpoints (Service / FastAPI / Flask Compatible)
# ══════════════════════════════════════════════════════════════════════════════

_API_SESSIONS: Dict[str, Dict[str, Any]] = {}


def health_check_route() -> Dict[str, str]:
    """Returns API health status and engine version."""
    return {"status": "healthy", "engine_version": ENGINE_VERSION}


def index_video_route(
    url_or_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    preferred_lang: str = "en",
    allow_whisper: bool = True,
) -> Dict[str, Any]:
    """API endpoint handler for indexing a YouTube video into the FAISS vector database."""
    vid = extract_video_id(url_or_id)
    if not vid:
        raise ValueError(f"Invalid YouTube URL or ID: {url_or_id}")

    if vid in _API_SESSIONS:
        entry = _API_SESSIONS[vid]
        return {
            "video_id": vid,
            "metadata": entry["transcript_data"].get("metadata", {}),
            "num_chunks": len(entry["chunks"]),
            "cached": True,
        }

    t_data = get_video_transcript(
        vid,
        preferred_lang=preferred_lang,
        allow_whisper_fallback=allow_whisper,
    )
    chunks = chunk_transcript(
        t_data["entries"],
        video_id=vid,
        target_chunk_words=chunk_size,
        overlap_words=chunk_overlap,
    )
    vs = TranscriptVectorStore()
    vs.build(chunks)

    _API_SESSIONS[vid] = {
        "transcript_data": t_data,
        "chunks": chunks,
        "vector_store": vs,
    }
    return {
        "video_id": vid,
        "metadata": t_data.get("metadata", {}),
        "num_chunks": len(chunks),
        "cached": False,
    }


def query_video_route(
    video_id: str,
    query: str,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """API endpoint handler for querying an indexed video and generating a grounded answer."""
    vid = extract_video_id(video_id) or video_id
    if vid not in _API_SESSIONS:
        raise KeyError(f"Video '{vid}' is not indexed yet. Call index_video_route first.")

    session = _API_SESSIONS[vid]
    retrieved = retrieve_relevant_chunks(
        vector_store=session["vector_store"],
        query=query,
        chunks=session["chunks"],
        top_k=top_k,
    )
    engine = RAGEngine(api_key=api_key, model_name=model_name)
    answer = engine.generate_answer(query=query, retrieved_chunks=retrieved)
    return {
        "video_id": vid,
        "query": query,
        "answer": answer,
        "sources": retrieved,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. Streamlit Session State & Video Indexing Routes
# ══════════════════════════════════════════════════════════════════════════════


def init_session_state() -> None:
    """Initializes all default session state keys if not already present."""
    default_keys: Dict[str, Any] = {
        "chat_history": [],
        "transcript_data": None,
        "chunks": [],
        "vector_store": TranscriptVectorStore(),
        "video_id": "",
        "url_input": "",
        "summary": "",
        "seek_seconds": 0,
        "show_video": True,
        "video_expanded": False,
        "split_view": False,
        "quiz_celebrated": False,
        "pending_prompt": None,
        "quiz_data": None,
        "quiz_answers": {},
        "quiz_submitted": {},
        "concept_map_data": None,
        "exam_qa_data": None,
        "indexed_videos_cache": {},
        "current_chat_id": None,
        "chat_created_at": None,
    }
    for key, val in default_keys.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_session_for_new_video() -> None:
    """Clears video-specific state for analyzing a fresh video."""
    st.session_state.transcript_data = None
    st.session_state.chunks = []
    st.session_state.vector_store.clear()
    st.session_state.chat_history = []
    st.session_state.video_id = ""
    st.session_state.url_input = ""
    st.session_state.summary = ""
    st.session_state.seek_seconds = 0
    st.session_state.video_expanded = False
    st.session_state.split_view = False
    st.session_state.quiz_celebrated = False
    st.session_state.pending_prompt = None
    st.session_state.quiz_data = None
    st.session_state.quiz_answers = {}
    st.session_state.quiz_submitted = {}
    st.session_state.concept_map_data = None
    st.session_state.exam_qa_data = None
    st.session_state.current_chat_id = None
    st.session_state.chat_created_at = None


def persist_current_chat() -> Optional[str]:
    """Saves the active chat session to disk if there are messages in chat_history."""
    vid = st.session_state.get("video_id", "")
    chat_history = st.session_state.get("chat_history") or []
    if not vid or not chat_history:
        return None

    t_data = st.session_state.get("transcript_data") or {}
    meta = t_data.get("metadata", {})
    chat_id = st.session_state.get("current_chat_id") or generate_chat_id(vid)
    created_at = st.session_state.get("chat_created_at") or datetime.now().isoformat()

    saved_id = save_chat_session({
        "chat_id": chat_id,
        "video_id": vid,
        "url": st.session_state.get("url_input") or f"https://www.youtube.com/watch?v={vid}",
        "title": meta.get("title", f"YouTube Video ({vid})"),
        "author": meta.get("author_name", "Unknown Channel"),
        "created_at": created_at,
        "chat_history": chat_history,
        "summary": st.session_state.get("summary", ""),
        "transcript_data": t_data,
        "chunks": st.session_state.get("chunks", []),
        "quiz_data": st.session_state.get("quiz_data"),
        "concept_map_data": st.session_state.get("concept_map_data"),
        "exam_qa_data": st.session_state.get("exam_qa_data"),
    })
    if saved_id:
        st.session_state.current_chat_id = saved_id
        st.session_state.chat_created_at = created_at
    return saved_id


def restore_chat_session(chat_id: str) -> bool:
    """Restores a previously saved chat session into Streamlit session state."""
    data = load_chat_session(chat_id)
    if not data:
        return False

    vid = data.get("video_id", "")
    chunks = data.get("chunks") or []
    t_data = data.get("transcript_data") or {
        "entries": [],
        "full_text": " ".join(c.get("text", "") for c in chunks),
        "metadata": {
            "title": data.get("title", f"YouTube Video ({vid})"),
            "author_name": data.get("author", "Unknown Channel"),
        },
    }

    cache = st.session_state.setdefault("indexed_videos_cache", {})
    if vid in cache and cache[vid].get("vector_store") is not None:
        vs = cache[vid]["vector_store"]
    else:
        vs = TranscriptVectorStore()
        if chunks:
            vs.build(chunks)
        if vid:
            cache[vid] = {
                "transcript_data": t_data,
                "chunks": chunks,
                "vector_store": vs,
                "summary": data.get("summary", ""),
                "quiz_data": data.get("quiz_data"),
                "concept_map_data": data.get("concept_map_data"),
                "exam_qa_data": data.get("exam_qa_data"),
            }

    st.session_state.transcript_data = t_data
    st.session_state.video_id = vid
    st.session_state.url_input = data.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
    st.session_state.chunks = chunks
    st.session_state.vector_store = vs
    st.session_state.chat_history = list(data.get("chat_history") or [])
    st.session_state.summary = data.get("summary", "")
    st.session_state.seek_seconds = 0
    st.session_state.video_expanded = False
    st.session_state.split_view = False
    st.session_state.quiz_celebrated = False
    st.session_state.pending_prompt = None
    st.session_state.quiz_data = data.get("quiz_data")
    st.session_state.quiz_answers = {}
    st.session_state.quiz_submitted = {}
    st.session_state.concept_map_data = None
    st.session_state.exam_qa_data = data.get("exam_qa_data")
    st.session_state.current_chat_id = data.get("chat_id", chat_id)
    st.session_state.chat_created_at = data.get("created_at")
    return True


def index_youtube_video(
    url: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    allow_whisper: bool = True,
    preferred_lang: str = "en",
) -> bool:
    """
    Extracts transcript, chunks text, and builds FAISS index.
    Checks session cache first for sub-second retrieval.
    """
    vid = extract_video_id(url)
    if not vid:
        st.error("Invalid YouTube URL or ID.")
        return False

    cache = st.session_state.get("indexed_videos_cache", {})
    if vid in cache:
        cached_entry = cache[vid]
        st.session_state.transcript_data = cached_entry["transcript_data"]
        st.session_state.video_id = vid
        st.session_state.chunks = cached_entry["chunks"]
        st.session_state.vector_store = cached_entry["vector_store"]
        st.session_state.url_input = url
        st.session_state.chat_history = []
        st.session_state.summary = cached_entry.get("summary", "")
        st.session_state.seek_seconds = 0
        st.session_state.pending_prompt = None
        st.session_state.quiz_data = cached_entry.get("quiz_data")
        st.session_state.quiz_answers = {}
        st.session_state.quiz_submitted = {}
        st.session_state.concept_map_data = cached_entry.get("concept_map_data")
        st.session_state.exam_qa_data = cached_entry.get("exam_qa_data")
        st.session_state.current_chat_id = None
        st.session_state.chat_created_at = None
        st.toast("Loaded instantly from cache!", icon="⚡")
        return True

    with st.status(f"Indexing video {vid} …", expanded=True) as status_box:
        try:
            def log_msg(m: str) -> None:
                status_box.write(f"→ {m}")

            log_msg("Retrieving transcript and video metadata …")
            data = get_video_transcript(
                vid,
                preferred_lang=preferred_lang,
                allow_whisper_fallback=allow_whisper,
                whisper_model_size="tiny",
                progress_callback=log_msg,
            )
            st.session_state.transcript_data = data
            st.session_state.video_id = vid

            log_msg("Chunking text with timestamp preservation …")
            chunks = chunk_transcript(
                data["entries"],
                video_id=vid,
                target_chunk_words=chunk_size,
                overlap_words=chunk_overlap,
            )
            st.session_state.chunks = chunks

            log_msg(f"Building semantic FAISS index over {len(chunks)} chunks …")
            st.session_state.vector_store.build(chunks)

            st.session_state.chat_history = []
            st.session_state.summary = ""
            st.session_state.url_input = url
            st.session_state.seek_seconds = 0
            st.session_state.pending_prompt = None
            st.session_state.quiz_data = None
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = {}
            st.session_state.concept_map_data = None
            st.session_state.exam_qa_data = None
            st.session_state.current_chat_id = None
            st.session_state.chat_created_at = None

            st.session_state.setdefault("indexed_videos_cache", {})[vid] = {
                "transcript_data": data,
                "chunks": chunks,
                "vector_store": st.session_state.vector_store,
            }

            logger.info("Successfully indexed video %s (%d chunks).", vid, len(chunks))
            status_box.update(label=f"Ready! {len(chunks)} chunks indexed.", state="complete", expanded=False)
            st.toast("Video indexed! Interactive features ready.", icon="🚀")
            return True
        except Exception as e:
            logger.error("Indexing failed for %s: %s", url, e)
            status_box.update(label="Indexing failed.", state="error")
            st.error(str(e))
            return False


# ══════════════════════════════════════════════════════════════════════════════
# 3. Reusable UI View & Component Routes
# ══════════════════════════════════════════════════════════════════════════════


def _format_chat_timestamp(iso_str: str) -> str:
    """Formats an ISO timestamp into a compact human-readable label."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%b %d, %H:%M")
    except ValueError:
        return iso_str[:16]


def _render_previous_chats_sidebar() -> None:
    """Renders the Previous Chats history list in the sidebar with restore & delete controls."""
    sessions = list_chat_sessions()
    st.markdown(
        f'<div class="sidebar-section-title">🕒 Previous Chats ({len(sessions)})</div>',
        unsafe_allow_html=True,
    )
    if not sessions:
        st.caption("No saved chats yet. Ask a question to store it here.")
        return

    active_cid = st.session_state.get("current_chat_id")
    container = st.container(height=210) if len(sessions) > 3 else st.container()
    with container:
        for s in sessions:
            cid = s["chat_id"]
            is_active = cid == active_cid
            raw_title = str(s.get("title") or s.get("video_id") or "Video Chat")
            short_title = raw_title[:24] + ("…" if len(raw_title) > 24 else "")
            q_count = s.get("question_count", 0)
            time_str = _format_chat_timestamp(s.get("updated_at", ""))
            preview = s.get("preview", "")
            prefix = "🟢" if is_active else "💬"
            help_text = f"{raw_title} · {q_count} Q&A · {time_str}\n{preview}"

            c_load, c_del = st.columns([4.2, 1], gap="small")
            with c_load:
                if st.button(
                    f"{prefix} {short_title}",
                    key=f"hist_load_{cid}",
                    help=help_text,
                    width="stretch",
                ):
                    if restore_chat_session(cid):
                        st.toast("Previous chat restored!", icon="💬")
                        st.rerun()
            with c_del:
                if st.button("🗑️", key=f"hist_del_{cid}", help="Delete chat", width="stretch"):
                    delete_chat_session(cid)
                    if is_active:
                        st.session_state.current_chat_id = None
                        st.session_state.chat_created_at = None
                    st.rerun()

    if st.button("Clear chat history", icon=":material/delete_sweep:", key="hist_clear_all", width="stretch"):
        clear_all_chat_sessions()
        st.session_state.current_chat_id = None
        st.session_state.chat_created_at = None
        st.toast("Cleared all saved chat history.", icon="🧹")
        st.rerun()


def render_sidebar() -> Dict[str, Any]:
    """Renders the sidebar navigation, brand header, API key input, and model parameters."""
    with st.sidebar:
        st.markdown(
            """
        <div class="sidebar-brand">
            <span style="font-size:1.3rem;">🎬</span>
            <span class="sidebar-brand-title">AskMyVideo</span>
            <span class="sidebar-badge">AI</span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.button("New video analysis", icon=":material/add_circle:", type="primary", width="stretch"):
            reset_session_for_new_video()
            st.rerun()

        if st.session_state.transcript_data and st.session_state.video_id:
            t_data = st.session_state.transcript_data
            meta = t_data.get("metadata", {})
            vid = st.session_state.video_id
            title = html.escape(str(meta.get("title", f"Video {vid}")))
            author = html.escape(str(meta.get("author_name", "Unknown Channel")))
            total_words = len(t_data.get("full_text", "").split())
            num_chunks = len(st.session_state.chunks)

            st.markdown(
                f"""
            <div class="active-video-card">
                <div style="font-size:0.63rem; font-weight:700; text-transform:uppercase; color:#34d399; margin-bottom:3px;">
                    ● Active workspace
                </div>
                <div class="active-video-title">{title}</div>
                <div class="active-video-meta">
                    <span>👤 {author}</span>
                    <span>⏱️ {total_words:,} words</span>
                    <span>✓✓ {num_chunks} chunks</span>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                if st.button("Clear Q&A", icon=":material/mop:", width="stretch"):
                    st.session_state.chat_history = []
                    st.session_state.pending_prompt = None
                    st.session_state.current_chat_id = None
                    st.session_state.chat_created_at = None
                    st.rerun()
            with col_c2:
                st.session_state.show_video = st.toggle("Video player", value=st.session_state.show_video)

        _render_previous_chats_sidebar()

        st.markdown('<div class="sidebar-section-title">Model &amp; retrieval</div>', unsafe_allow_html=True)

        default_key = (
            os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        ).strip()
        api_key_input = st.text_input(
            "Gemini API Key",
            value=default_key,
            type="password",
            placeholder="AIzaSy...",
            help="Free API key from aistudio.google.com",
        )
        if api_key_input:
            os.environ["GEMINI_API_KEY"] = api_key_input
            os.environ["GOOGLE_API_KEY"] = api_key_input

        model_choice = st.selectbox(
            "Gemini Model",
            KNOWN_WORKING_MODELS,
            index=0,
            help="gemini-flash-lite-latest provides ultra-fast (<1.5s) streaming Q&A responses.",
        )

        top_k = st.slider("Context Chunks (Top-K)", min_value=2, max_value=8, value=DEFAULT_TOP_K, step=1)

        with st.expander("Advanced Chunking & Whisper", expanded=False):
            chunk_size = st.slider("Chunk Size", 100, 350, DEFAULT_CHUNK_SIZE, 20)
            chunk_overlap = st.slider("Overlap", 10, 80, DEFAULT_CHUNK_OVERLAP, 10)
            allow_whisper = st.checkbox("Whisper AI Fallback", value=True)
            preferred_lang = st.selectbox("Preferred Language", ["en", "es", "fr", "de", "hi", "ja", "pt"])

        return {
            "api_key": api_key_input,
            "model_name": model_choice,
            "top_k": top_k,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "allow_whisper": allow_whisper,
            "preferred_lang": preferred_lang,
        }


def render_hero(index_video_fn: Callable[[str], bool]) -> None:
    """Renders the welcoming interactive hero banner, URL form, curated lectures, and recent chats."""
    st.markdown(
        """
    <div class="chat-hero-container">
        <div class="chat-hero-icon">🎬</div>
        <div class="chat-hero-title">AskMyVideo</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True, horizontal_alignment="center"):
        st.badge("Grounded RAG", icon=":material/verified:", color="green")
        st.badge("Concept Graph", icon=":material/hub:", color="blue")
        st.badge("Quiz Arena", icon=":material/sports_esports:", color="violet")
        st.badge("2M & 8M Exam Bank", icon=":material/school:", color="orange")
        st.badge("Timestamp Seek", icon=":material/schedule:", color="gray")

    st.space("small")

    _, c_center, _ = st.columns([1, 6, 1])
    with c_center:
        with st.form("hero_index_form", border=False):
            c_in, c_act = st.columns([4, 1.3], gap="small", vertical_alignment="center")
            with c_in:
                hero_url = st.text_input(
                    "YouTube URL",
                    value=st.session_state.url_input,
                    placeholder="Paste any YouTube link or video ID and press Enter…",
                    label_visibility="collapsed",
                )
            with c_act:
                submitted = st.form_submit_button(
                    "Index & launch",
                    icon=":material/rocket_launch:",
                    type="primary",
                    width="stretch",
                )
            if submitted:
                if hero_url.strip():
                    if index_video_fn(hero_url.strip()):
                        st.rerun()
                else:
                    st.warning("Please paste a valid YouTube URL.")

        st.space("small")
        st.caption("Or start immediately with a curated lecture", text_alignment="center")

        c1, c2, c3 = st.columns(3, gap="medium")
        for col, sample in zip((c1, c2, c3), SAMPLE_VIDEOS[:3]):
            with col:
                with st.container(border=True, height="stretch"):
                    st.badge(sample["tag"], color="green")
                    st.markdown(f"**{sample['title']}**")
                    st.caption(f"by {sample['author']}")
                    if st.button(
                        "Launch studio",
                        icon=":material/play_arrow:",
                        key=f"btn_sample_{sample['author']}",
                        width="stretch",
                    ):
                        st.session_state.url_input = sample["url"]
                        if index_video_fn(sample["url"]):
                            st.rerun()

        recent_chats = list_chat_sessions(limit=3)
        if recent_chats:
            st.space("medium")
            st.caption("Resume a recent study session", text_alignment="center")
            r_cols = st.columns(len(recent_chats), gap="medium")
            for idx, rc in enumerate(recent_chats):
                with r_cols[idx]:
                    with st.container(border=True, height="stretch"):
                        rc_title = str(rc.get("title") or rc.get("video_id") or "Video Chat")
                        short_rc = rc_title[:36] + ("…" if len(rc_title) > 36 else "")
                        st.badge(f"{rc.get('question_count', 0)} Q&A", icon=":material/chat:", color="blue")
                        st.markdown(f"**{short_rc}**")
                        st.caption(rc.get("preview") or _format_chat_timestamp(rc.get("updated_at", "")))
                        if st.button(
                            "Resume chat",
                            icon=":material/history:",
                            key=f"hero_resume_{rc['chat_id']}",
                            width="stretch",
                        ):
                            if restore_chat_session(rc["chat_id"]):
                                st.toast("Previous chat restored!", icon="💬")
                                st.rerun()


def extract_timeline_landmarks(entries: List[Dict[str, Any]], count: int = 5) -> List[Tuple[float, str, str]]:
    """Extracts evenly spaced chronological landmarks across the video timeline."""
    if not entries:
        return []
    total = len(entries)
    if total <= count:
        return [(e.get("start", 0), e.get("start_str", "00:00"), e.get("text", "")[:35] + "…") for e in entries]
    step = max(1, total // count)
    landmarks = []
    for idx in range(0, total, step)[:count]:
        e = entries[idx]
        snippet = e.get("text", "").strip()
        snippet = (snippet[:28] + "…") if len(snippet) > 28 else snippet
        landmarks.append((float(e.get("start", 0)), e.get("start_str", "00:00"), snippet))
    return landmarks


def _parse_timestamp_input(raw: str) -> Optional[int]:
    """Parses 'MM:SS', 'HH:MM:SS', or plain seconds into integer seconds."""
    text = (raw or "").strip()
    if not text:
        return None
    if text.isdigit():
        return max(0, int(text))
    parts = text.split(":")
    if len(parts) in (2, 3) and all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 2:
            return max(0, nums[0] * 60 + nums[1])
        return max(0, nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


def render_timeline_landmarks(entries: List[Dict[str, Any]], count: int = 5) -> None:
    """Renders interactive timeline chapter landmark chips that seek the video player."""
    landmarks = extract_timeline_landmarks(entries, count=count)
    if not landmarks:
        return
    with st.container(border=True):
        st.caption(":material/timeline: **Timeline landmarks** — click any chapter to jump the player")
        t_cols = st.columns(len(landmarks), gap="small")
        for l_idx, (t_sec, t_str, t_label) in enumerate(landmarks):
            with t_cols[l_idx]:
                if st.button(
                    f"{t_str} · {t_label}",
                    icon=":material/play_arrow:",
                    key=f"landmark_{l_idx}",
                    width="stretch",
                ):
                    st.session_state.seek_seconds = int(t_sec)
                    st.session_state.show_video = True
                    st.rerun()


def render_video_player(video_id: str, seek_seconds: int = 0, in_split: bool = False) -> None:
    """Renders an interactive YouTube video player with quick-seek, size toggle, and fullscreen button."""
    if not st.session_state.get("show_video", True):
        return

    is_expanded = st.session_state.get("video_expanded", False) and not in_split
    fullscreen_btn_html = """
    <button onclick="
        const docs = [document];
        try { if (window.parent && window.parent.document !== document) docs.push(window.parent.document); } catch(e) {}
        for (const doc of docs) {
            const iframes = doc.querySelectorAll('iframe');
            for (const f of iframes) {
                if (f.src && f.src.includes('youtube')) {
                    if (f.requestFullscreen) f.requestFullscreen();
                    else if (f.webkitRequestFullscreen) f.webkitRequestFullscreen();
                    return;
                }
            }
        }
    " style="
        width:100%; height:38px; border-radius:10px; border:1px solid #00a884;
        background:linear-gradient(135deg, #00a884, #059669); color:#04120d;
        font-weight:700; font-size:0.82rem; cursor:pointer;
        font-family:Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    ">⛶ Full screen</button>
    """

    def _render_jump_controls() -> None:
        c_back, c_fwd, c_fs = st.columns([1, 1, 1.3], gap="small")
        with c_back:
            if st.button("-15s", icon=":material/replay_10:", key="vid_back_15", width="stretch"):
                st.session_state.seek_seconds = max(0, int(seek_seconds) - 15)
                st.rerun()
        with c_fwd:
            if st.button("+15s", icon=":material/forward_10:", key="vid_fwd_15", width="stretch"):
                st.session_state.seek_seconds = int(seek_seconds) + 15
                st.rerun()
        with c_fs:
            st.html(fullscreen_btn_html, unsafe_allow_javascript=True)

        with st.form("quick_seek_form", border=False):
            c_ts, c_go = st.columns([3, 1], gap="small", vertical_alignment="center")
            with c_ts:
                ts_raw = st.text_input(
                    "Jump to timestamp",
                    placeholder="Jump to MM:SS or seconds (e.g. 02:30)",
                    label_visibility="collapsed",
                    key="quick_seek_input",
                )
            with c_go:
                if st.form_submit_button("Jump", icon=":material/skip_next:", width="stretch"):
                    parsed = _parse_timestamp_input(ts_raw)
                    if parsed is not None:
                        st.session_state.seek_seconds = parsed
                        st.rerun()
                    else:
                        st.toast("Enter seconds (e.g. 90) or MM:SS (e.g. 01:30)", icon="⏱️")

    with st.expander(f"Video player (at {seek_seconds}s)", icon=":material/smart_display:", expanded=True):
        if in_split or is_expanded:
            st.markdown(
                "<style>[data-testid='stVideo'] { max-width: 100% !important; border-radius: 12px; overflow: hidden; }</style>",
                unsafe_allow_html=True,
            )
            st.video(
                f"https://www.youtube.com/watch?v={video_id}",
                start_time=int(seek_seconds),
                autoplay=True,
            )
            _render_jump_controls()
            if not in_split:
                if st.button("Compact size", icon=":material/close_fullscreen:", key="btn_compact_video"):
                    st.session_state.video_expanded = False
                    st.rerun()
        else:
            st.markdown(
                "<style>[data-testid='stVideo'] { max-width: 360px !important; border-radius: 12px; overflow: hidden; }</style>",
                unsafe_allow_html=True,
            )
            c_vid, c_ctrl = st.columns([1.35, 2.65], gap="medium", vertical_alignment="center")
            with c_vid:
                st.video(
                    f"https://www.youtube.com/watch?v={video_id}",
                    start_time=int(seek_seconds),
                    autoplay=True,
                )
            with c_ctrl:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(f"Seek: {seek_seconds}s", icon=":material/schedule:", color="green")
                    if st.button("Expand width", icon=":material/open_in_full:", key="btn_expand_video"):
                        st.session_state.video_expanded = True
                        st.rerun()
                _render_jump_controls()


def render_sources(sources: List[Dict[str, Any]], video_id: str, message_idx: int) -> None:
    """Renders retrieved transcript source cards with similarity relevance meter and playback seek buttons."""
    for s_idx, s in enumerate(sources, 1):
        score = s.get("similarity_score", 0.0)
        pct = int(min(max(score, 0.0), 1.0) * 100)
        start_s = s.get("start_str", "00:00")
        end_s = s.get("end_str", "00:00")
        start_time_val = float(s.get("start_time", 0))
        link = s.get("youtube_link", f"https://www.youtube.com/watch?v={video_id}")
        text = s.get("text", "")

        c_meta, c_jump = st.columns([4, 1])
        with c_meta:
            st.markdown(
                f"""
            <div class="source-box-card">
                <div class="source-box-meta">
                    <a class="source-link-chip" href="{link}" target="_blank">
                        🔗 YouTube [{start_s} – {end_s}]
                    </a>
                    <div>
                        <span style="font-size:0.68rem; color:#71717a;">Relevance:</span>
                        <span style="font-weight:600; color:#a1a1aa; font-size:0.7rem;">{score:.2f}</span>
                        <div class="rel-meter-bg"><div class="rel-meter-fill" style="width:{pct}%"></div></div>
                    </div>
                </div>
                <div style="color:#71717a; line-height:1.5;">{text}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        with c_jump:
            if st.button(f"Play {start_s}", icon=":material/play_arrow:", key=f"jump_{message_idx}_{s_idx}", width="stretch"):
                st.session_state.seek_seconds = int(start_time_val)
                st.session_state.show_video = True
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 4. 6-Tab Interactive Intelligence Studio Routes
# ══════════════════════════════════════════════════════════════════════════════


def render_copilot_tab(
    video_id: str,
    chunks: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    top_k: int,
    get_rag_engine_fn: Callable[[str, str], Any],
) -> None:
    """Renders Tab 1: AI Copilot with segmented action palette, starter chips, and grounded streaming Q&A."""
    st.caption(":material/bolt: **Quick action palette** — select a mode and click an action")
    palette_options = list(PALETTE_MAP.keys())
    selected_palette = st.segmented_control(
        "Action Mode",
        palette_options,
        default=palette_options[0],
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="copilot_palette_mode",
    )
    palette_tabs = selected_palette or palette_options[0]

    actions = PALETTE_MAP.get(palette_tabs, PALETTE_MAP["🎯 Synthesize"])
    p_cols = st.columns(len(actions), gap="small")
    for i, (label, query_text) in enumerate(actions):
        with p_cols[i]:
            if st.button(label, key=f"pal_btn_{palette_tabs}_{i}", width="stretch"):
                st.session_state.pending_prompt = {"display": label, "query": query_text, "force_synthesis": True}
                st.rerun()

    if not st.session_state.chat_history:
        with st.container(border=True):
            st.markdown("**Ready to explore this video?** Pick a starter question or ask anything below.")
            starters = [
                "Give me a 60-second overview of the main points",
                "Explain the hardest concept in simple terms",
                "What practical examples are shared?",
                "List key technical terms defined here",
            ]
            with st.container(horizontal=True):
                for s_idx, starter in enumerate(starters):
                    if st.button(starter, icon=":material/auto_awesome:", key=f"starter_{s_idx}"):
                        st.session_state.pending_prompt = starter
                        st.rerun()

    for msg_idx, msg in enumerate(st.session_state.chat_history):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"Verified excerpts ({len(sources)} timestamps)", icon=":material/library_books:", expanded=False):
                    render_sources(sources, video_id, message_idx=msg_idx)

            followups = msg.get("followups", [])
            if role == "assistant" and followups:
                st.markdown('<div class="followup-title">💡 Explore Next:</div>', unsafe_allow_html=True)
                with st.container(horizontal=True):
                    for f_idx, f_query in enumerate(followups):
                        if st.button(f_query, icon=":material/arrow_forward:", key=f"fup_{msg_idx}_{f_idx}"):
                            st.session_state.pending_prompt = f_query
                            st.rerun()

    user_input = st.chat_input("Ask any question about this video (or pick a mode/chip above) …")
    prompt_to_run = None
    display_prompt = None
    force_synthesis = False

    if st.session_state.pending_prompt:
        val = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        if isinstance(val, dict):
            display_prompt = val.get("display")
            prompt_to_run = val.get("query")
            force_synthesis = val.get("force_synthesis", False)
        else:
            display_prompt = val
            prompt_to_run = val
    elif user_input:
        display_prompt = user_input
        prompt_to_run = user_input

    if prompt_to_run:
        if not api_key:
            st.error("Please provide your Gemini API Key in the left sidebar to generate grounded answers.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": display_prompt})
            with st.chat_message("user"):
                st.markdown(display_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing transcript excerpts …"):
                    retrieved_chunks = retrieve_relevant_chunks(
                        vector_store=st.session_state.vector_store,
                        query=prompt_to_run,
                        chunks=chunks,
                        top_k=top_k,
                        force_synthesis=force_synthesis,
                    )

                try:
                    rag = get_rag_engine_fn(api_key, model_name)
                    stream_gen = rag.generate_answer_stream(
                        query=prompt_to_run,
                        retrieved_chunks=retrieved_chunks,
                        chat_history=st.session_state.chat_history,
                    )
                    full_response = st.write_stream(stream_gen)

                    if retrieved_chunks:
                        with st.expander(f"Verified excerpts ({len(retrieved_chunks)} timestamps)", icon=":material/library_books:", expanded=False):
                            render_sources(retrieved_chunks, video_id, message_idx=len(st.session_state.chat_history))

                    p_lower = prompt_to_run.lower()
                    if "summary" in p_lower or "breakdown" in p_lower or "thesis" in p_lower:
                        sample_followups = [
                            "Explain the hardest concept mentioned simply",
                            "What are the practical applications of these ideas?",
                            "Give me a quick 3-question quiz on this video",
                        ]
                    elif "implement" in p_lower or "playbook" in p_lower:
                        sample_followups = [
                            "What are common pitfalls or mistakes to avoid?",
                            "Can you give code or a concrete implementation example?",
                            "What are the key trade-offs mentioned?",
                        ]
                    else:
                        sample_followups = [
                            "Can you give a concrete example of this?",
                            "How does this relate to the rest of the video?",
                            "What are the key takeaways from this part?",
                        ]

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": retrieved_chunks,
                        "followups": sample_followups,
                    })
                    persist_current_chat()
                    st.rerun()
                except Exception as err:
                    st.error(f"Error: {str(err)}")


def render_concept_map_tab(
    video_id: str,
    chunks: List[Dict[str, Any]],
    entries: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    get_rag_engine_fn: Callable[[str, str], Any],
) -> None:
    """Renders Tab 2: Interactive Concept Map & Timeline Radar."""
    st.subheader("Visual concept network & timeline radar", anchor=False)
    st.caption(
        "Explore topic density across the video, filter concepts by category, inspect relationships, and jump directly to timestamps."
    )

    if entries:
        with st.container(border=True):
            st.markdown("**Video discussion density radar**")
            durations = [float(e.get("start", 0)) for e in entries]
            max_dur = max(durations) if durations else 600
            bin_size = max(60, int(max_dur / 10))
            bins = list(range(0, int(max_dur) + bin_size, bin_size))
            labels = [f"{b//60:02d}:00" for b in bins[:-1]]

            counts = [0] * (len(bins) - 1)
            for d in durations:
                idx = min(int(d // bin_size), len(counts) - 1)
                counts[idx] += 1

            df_radar = pd.DataFrame({"Timeline Segment": labels, "Topic Density": counts})
            st.bar_chart(df_radar.set_index("Timeline Segment"), color="#00a884", height=180)

    if st.session_state.concept_map_data is None:
        with st.container(border=True):
            st.markdown("**Synthesize concept network**")
            st.caption("Automatically map the key principles, prerequisites, and relationships across the video.")
            if st.button(
                "Generate concept network map",
                icon=":material/hub:",
                type="primary",
                width="stretch",
            ):
                with st.spinner("Synthesizing conceptual graph from transcript …"):
                    try:
                        rag = get_rag_engine_fn(api_key, model_name)
                        st.session_state.concept_map_data = rag.generate_concept_map(chunks)
                    except Exception:
                        st.session_state.concept_map_data = RAGEngine(
                            api_key="mock", model_name="gemini-flash-lite-latest"
                        ).generate_concept_map(chunks)
                    cache = st.session_state.setdefault("indexed_videos_cache", {})
                    if video_id in cache:
                        cache[video_id]["concept_map_data"] = st.session_state.concept_map_data
                    persist_current_chat()
                st.rerun()
    else:
        cmap = st.session_state.concept_map_data
        nodes = cmap.get("nodes", [])
        edges = cmap.get("edges", [])
        node_lookup = {n.get("id"): n.get("label", n.get("id")) for n in nodes}
        categories = sorted({str(n.get("category", "Concept")) for n in nodes})

        c_filter, c_search, c_map_btn = st.columns([2, 1.5, 1], vertical_alignment="center")
        with c_filter:
            cat_options = ["All"] + categories
            chosen_cat = st.segmented_control(
                "Filter category",
                cat_options,
                default="All",
                required=True,
                label_visibility="collapsed",
                key="cmap_cat_filter",
            ) or "All"
        with c_search:
            cmap_query = st.text_input(
                "Search concepts",
                placeholder="Filter concepts…",
                label_visibility="collapsed",
                key="cmap_search_input",
            ).strip().lower()
        with c_map_btn:
            if st.button("Refresh map", icon=":material/refresh:", width="stretch"):
                st.session_state.concept_map_data = None
                st.rerun()

        filtered_nodes = [
            n
            for n in nodes
            if (chosen_cat == "All" or str(n.get("category", "Concept")) == chosen_cat)
            and (
                not cmap_query
                or cmap_query in str(n.get("label", "")).lower()
                or cmap_query in str(n.get("description", "")).lower()
            )
        ]

        if not filtered_nodes:
            st.caption("No concepts match the current filter.")
        else:
            cols = st.columns(3, gap="medium")
            for idx, node in enumerate(filtered_nodes):
                with cols[idx % 3]:
                    nid = node.get("id")
                    n_label = html.escape(str(node.get("label", "Concept")))
                    n_cat = html.escape(str(node.get("category", "Concept")))
                    n_tstr = html.escape(str(node.get("timestamp_str", "00:00")))
                    n_tsec = int(node.get("timestamp_sec", 0))
                    n_desc = html.escape(str(node.get("description", "")))

                    out_edges = [
                        f"<span class='concept-edge-pill'>→ {html.escape(str(e.get('relation', 'relates to')))}: {html.escape(str(node_lookup.get(e.get('target'), e.get('target', ''))))}</span>"
                        for e in edges
                        if e.get("source") == nid
                    ]
                    edges_html = f"<div style='margin-top:6px;'>{''.join(out_edges)}</div>" if out_edges else ""

                    st.markdown(
                        f"""
                    <div class="concept-node-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span class="feature-badge">{n_cat}</span>
                            <span style="font-size:0.75rem; color:#38bdf8; font-weight:700;">[{n_tstr}]</span>
                        </div>
                        <div class="concept-node-title">{n_label}</div>
                        <div class="concept-node-desc">{n_desc}</div>
                        {edges_html}
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

                    c_seek, c_ask = st.columns(2, gap="small")
                    with c_seek:
                        if st.button(f"Seek {n_tstr}", icon=":material/play_arrow:", key=f"cnode_seek_{idx}", width="stretch"):
                            st.session_state.seek_seconds = n_tsec
                            st.session_state.show_video = True
                            st.rerun()
                    with c_ask:
                        if st.button("Deep dive", icon=":material/search:", key=f"cnode_ask_{idx}", width="stretch"):
                            st.session_state.pending_prompt = (
                                f"Deep-dive into {node.get('label', 'this concept')}: How does the video explain it and why is it critical?"
                            )
                            st.rerun()


def render_quiz_tab(
    video_id: str,
    chunks: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    get_rag_engine_fn: Callable[[str, str], Any],
) -> None:
    """Renders Tab 3: Interactive Gamified Quiz Arena."""
    st.subheader("Gamified AI knowledge arena", anchor=False)
    st.caption("Test your comprehension with instant grading, accuracy metrics, and video proof clips.")

    if st.session_state.quiz_data is None:
        with st.container(border=True):
            st.markdown("**Ready to test what you learned?**")
            st.caption("Generate conceptual multiple-choice questions linked to exact timestamps in the video.")
            if st.button("Generate knowledge quiz", icon=":material/sports_esports:", type="primary", width="stretch"):
                with st.spinner("Designing conceptual quiz questions from transcript …"):
                    try:
                        rag = get_rag_engine_fn(api_key, model_name)
                        st.session_state.quiz_data = rag.generate_quiz(chunks, num_questions=3)
                    except Exception:
                        st.session_state.quiz_data = RAGEngine(
                            api_key="mock", model_name="gemini-flash-lite-latest"
                        ).generate_quiz(chunks, num_questions=3)
                    st.session_state.quiz_celebrated = False
                    cache = st.session_state.setdefault("indexed_videos_cache", {})
                    if video_id in cache:
                        cache[video_id]["quiz_data"] = st.session_state.quiz_data
                    persist_current_chat()
                st.rerun()
    else:
        quiz_items = st.session_state.quiz_data or []
        total_q = len(quiz_items)
        correct_count = sum(
            1
            for q in quiz_items
            if st.session_state.quiz_submitted.get(q["id"])
            and st.session_state.quiz_answers.get(q["id"]) == q["correct_index"]
        )
        submitted_count = sum(1 for q in quiz_items if st.session_state.quiz_submitted.get(q["id"]))
        score_pct = int((correct_count / total_q) * 100) if total_q > 0 else 0

        m1, m2, m3, m_act = st.columns([1, 1, 1, 1.1], gap="small", vertical_alignment="center")
        with m1:
            st.metric("Score", f"{correct_count} / {total_q}", border=True)
        with m2:
            st.metric("Answered", f"{submitted_count} / {total_q}", border=True)
        with m3:
            st.metric("Accuracy", f"{score_pct}%", border=True)
        with m_act:
            if st.button("Retry quiz", icon=":material/replay:", key="btn_retry_quiz", width="stretch"):
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = {}
                st.session_state.quiz_celebrated = False
                st.rerun()
            if st.button("New quiz", icon=":material/refresh:", key="btn_fresh_quiz", width="stretch"):
                st.session_state.quiz_data = None
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = {}
                st.session_state.quiz_celebrated = False
                st.rerun()

        st.progress(correct_count / max(1, total_q))
        if total_q > 0 and submitted_count == total_q and correct_count == total_q:
            st.success("Perfect score! You mastered every question in this arena.", icon=":material/emoji_events:")
            if not st.session_state.get("quiz_celebrated"):
                st.balloons()
                st.session_state.quiz_celebrated = True

        for q_idx, q in enumerate(quiz_items):
            qid = q["id"]
            q_text = html.escape(str(q.get("question", "")))
            options = q.get("options", [])
            correct_idx = q.get("correct_index", 0)
            expl = q.get("explanation", "")
            t_str = q.get("timestamp_str", "00:00")
            t_sec = q.get("timestamp_sec", 0)

            with st.container(border=True):
                st.markdown(
                    f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span class="feature-badge">Question {q_idx + 1}</span>
                    <span style="font-size:0.75rem; color:#38bdf8; font-weight:700;">Clip: [{html.escape(str(t_str))}]</span>
                </div>
                <div class="quiz-question-title">{q_text}</div>
                """,
                    unsafe_allow_html=True,
                )

                current_choice = st.session_state.quiz_answers.get(qid, None)
                choice = st.radio(
                    f"Options for Q{q_idx+1}",
                    options,
                    index=current_choice if current_choice is not None else 0,
                    key=f"radio_q_{qid}",
                    label_visibility="collapsed",
                )
                selected_idx = options.index(choice) if choice in options else 0

                with st.container(horizontal=True):
                    if st.button("Check answer", icon=":material/check_circle:", key=f"btn_check_{qid}", type="primary"):
                        st.session_state.quiz_answers[qid] = selected_idx
                        st.session_state.quiz_submitted[qid] = True
                        st.rerun()
                    if st.button(f"Proof clip [{t_str}]", icon=":material/play_arrow:", key=f"proof_seek_{qid}"):
                        st.session_state.seek_seconds = int(t_sec)
                        st.session_state.show_video = True
                        st.rerun()

                if st.session_state.quiz_submitted.get(qid):
                    ans = st.session_state.quiz_answers.get(qid)
                    if ans == correct_idx:
                        st.success(f"**Correct!** {expl}", icon=":material/check_circle:")
                    else:
                        st.error(f"**Incorrect.** Correct answer: **{options[correct_idx]}**\n\n_{expl}_", icon=":material/cancel:")


def _expand_exam_item_with_rag(
    item: Dict[str, Any],
    marks: int,
    chunks: List[Dict[str, Any]],
    rag: RAGEngine,
) -> None:
    """Uses vector RAG retrieval across the transcript to expand a single exam answer in detail."""
    question = str(item.get("question", "")).strip()
    current_answer = str(item.get("answer", "")).strip()
    if not question:
        return

    retrieved = retrieve_relevant_chunks(
        vector_store=st.session_state.vector_store,
        query=question,
        chunks=chunks,
        top_k=6,
        force_synthesis=(marks >= 8),
    )
    item["answer"] = rag.expand_exam_answer(
        question=question,
        current_answer=current_answer,
        marks=marks,
        retrieved_chunks=retrieved,
    )
    item["detailed"] = True


def _render_exam_qa_cards(
    items: List[Dict[str, Any]],
    marks: int,
    key_prefix: str,
    expand_answers: bool,
    on_expand_fn: Callable[[Dict[str, Any], int], None],
) -> None:
    """Renders 2-mark or 8-mark exam Q&A cards with detailed expansion and timestamp seek buttons."""
    marks_label = f"{marks} Marks"
    for idx, item in enumerate(items, 1):
        item_key = item.get("id", idx)
        q_text = html.escape(str(item.get("question", "")))
        a_text = item.get("answer", "")
        t_str = item.get("timestamp_str", "00:00")
        t_sec = int(item.get("timestamp_sec", 0))
        is_detailed = bool(item.get("detailed", False))
        detail_badge = (
            "<span class='feature-badge' style='background:rgba(56,189,248,0.16); color:#38bdf8; border-color:rgba(56,189,248,0.38);'>✨ Detailed</span>"
            if is_detailed
            else ""
        )

        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:8px;">
                    <div style="display:flex; align-items:center; gap:6px;">
                        <span class="feature-badge">Q{idx} · {marks_label}</span>
                        {detail_badge}
                    </div>
                    <span style="font-size:0.75rem; color:#38bdf8; font-weight:700;">Clip: [{html.escape(str(t_str))}]</span>
                </div>
                <div class="quiz-question-title">{q_text}</div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("View model answer", icon=":material/lightbulb:", expanded=expand_answers):
                st.markdown(a_text)
                with st.container(horizontal=True):
                    if st.button(
                        f"Play video clip [{t_str}]",
                        icon=":material/play_arrow:",
                        key=f"exam_seek_{key_prefix}_{item_key}_{idx}",
                    ):
                        st.session_state.seek_seconds = t_sec
                        st.session_state.show_video = True
                        st.rerun()
                    expand_label = "Deepen further" if is_detailed else "Expand in detail"
                    if st.button(
                        expand_label,
                        icon=":material/auto_awesome:",
                        key=f"exam_expand_{key_prefix}_{item_key}_{idx}",
                        help="Retrieve extra transcript context and generate a thorough detailed answer",
                    ):
                        on_expand_fn(item, marks)
                        st.rerun()


def render_exam_qa_tab(
    video_id: str,
    chunks: List[Dict[str, Any]],
    api_key: str,
    model_name: str,
    get_rag_engine_fn: Callable[[str, str], Any],
) -> None:
    """Renders Tab 4: Interactive Exam Question Bank for generating 2-mark and 8-mark Q&A."""
    st.subheader("Exam question & answer bank (2-mark & 8-mark)", anchor=False)
    st.caption(
        "Generate exam-ready 2-mark short answers and 8-mark long answers grounded in the video, with RAG-powered detail expansion."
    )

    c_n2, c_n8, c_depth = st.columns([1.2, 1.2, 1.3], gap="medium", vertical_alignment="bottom")
    with c_n2:
        num_2m = st.slider("Number of 2-mark questions", min_value=2, max_value=10, value=5, step=1, key="slider_num_2m")
    with c_n8:
        num_8m = st.slider("Number of 8-mark questions", min_value=1, max_value=6, value=3, step=1, key="slider_num_8m")
    with c_depth:
        depth_mode = st.segmented_control(
            "Answer depth",
            ["Detailed (In-Depth)", "Concise"],
            default="Detailed (In-Depth)",
            required=True,
            key="exam_depth_mode",
        ) or "Detailed (In-Depth)"
    is_detailed = depth_mode.startswith("Detailed")

    def _get_rag_or_mock() -> RAGEngine:
        try:
            return get_rag_engine_fn(api_key, model_name)
        except Exception:
            return RAGEngine(api_key="mock", model_name="gemini-flash-lite-latest")

    def _sync_exam_cache() -> None:
        cache = st.session_state.setdefault("indexed_videos_cache", {})
        if video_id in cache:
            cache[video_id]["exam_qa_data"] = st.session_state.exam_qa_data
        persist_current_chat()

    def _generate_and_store_exam_qa() -> None:
        with st.spinner("Generating 2-mark & 8-mark exam questions and detailed answers …"):
            rag = _get_rag_or_mock()
            st.session_state.exam_qa_data = rag.generate_exam_qa(
                chunks,
                num_2m=num_2m,
                num_8m=num_8m,
                detailed=is_detailed,
            )
            _sync_exam_cache()

    def _expand_single(item: Dict[str, Any], marks: int) -> None:
        with st.spinner(f"Retrieving full transcript context to expand {marks}-mark answer …"):
            rag = _get_rag_or_mock()
            _expand_exam_item_with_rag(item, marks, chunks, rag)
            _sync_exam_cache()
            st.toast(f"Expanded {marks}-mark answer in detail!", icon="✨")

    if st.session_state.exam_qa_data is None:
        with st.container(border=True):
            st.markdown("**2-Mark & 8-Mark Exam Generator**")
            st.caption("Synthesize structured 2-mark definitions and comprehensive 8-mark essay answers with exact video timestamps.")
            if st.button("Generate 2-mark & 8-mark Q&A", icon=":material/school:", type="primary", width="stretch"):
                _generate_and_store_exam_qa()
                st.rerun()
    else:
        exam_data = st.session_state.exam_qa_data or {}
        two_mark = exam_data.get("two_mark") or []
        eight_mark = exam_data.get("eight_mark") or []

        c_filter, c_search = st.columns([1.8, 1.2], gap="small", vertical_alignment="center")
        with c_filter:
            view_mode = st.segmented_control(
                "Filter Marks",
                ["All Questions", "2-Mark Only", "8-Mark Only"],
                default="All Questions",
                required=True,
                label_visibility="collapsed",
                key="exam_qa_filter",
            ) or "All Questions"
        with c_search:
            exam_search = st.text_input(
                "Search exam questions",
                placeholder="Filter by keyword…",
                label_visibility="collapsed",
                key="exam_qa_search",
            ).strip().lower()

        with st.container(horizontal=True, vertical_alignment="center"):
            self_test = st.toggle("Self-test mode (hide answers)", value=False, key="exam_self_test_toggle")
            if st.button(
                "Expand all in detail",
                icon=":material/auto_awesome:",
                type="primary",
                key="btn_expand_all_exam_qa",
                help="Use RAG retrieval across the video to expand every 2-mark and 8-mark answer into a detailed version",
            ):
                with st.spinner("Intelligently expanding all 2-mark & 8-mark answers using transcript RAG …"):
                    rag = _get_rag_or_mock()
                    for item in two_mark:
                        _expand_exam_item_with_rag(item, 2, chunks, rag)
                    for item in eight_mark:
                        _expand_exam_item_with_rag(item, 8, chunks, rag)
                    _sync_exam_cache()
                    st.toast("All 2-mark & 8-mark answers expanded in detail!", icon="✨")
                st.rerun()
            st.download_button(
                "Download Q&A (.txt)",
                icon=":material/download:",
                data=export_exam_qa_to_text(exam_data),
                file_name=f"exam_qa_{video_id}.txt",
                mime="text/plain",
            )
            if st.button("Regenerate", icon=":material/refresh:", key="btn_regen_exam_qa"):
                _generate_and_store_exam_qa()
                st.rerun()

        def _matches_exam(item: Dict[str, Any]) -> bool:
            if not exam_search:
                return True
            return (
                exam_search in str(item.get("question", "")).lower()
                or exam_search in str(item.get("answer", "")).lower()
            )

        filtered_2m = [item for item in two_mark if _matches_exam(item)]
        filtered_8m = [item for item in eight_mark if _matches_exam(item)]

        if view_mode in ("All Questions", "2-Mark Only"):
            st.markdown(f"#### Part A — 2-Mark Questions ({len(filtered_2m)})")
            if filtered_2m:
                _render_exam_qa_cards(
                    filtered_2m,
                    marks=2,
                    key_prefix="2m",
                    expand_answers=not self_test,
                    on_expand_fn=_expand_single,
                )
            else:
                st.caption("No matching 2-mark questions.")

        if view_mode in ("All Questions", "8-Mark Only"):
            st.markdown(f"#### Part B — 8-Mark Questions ({len(filtered_8m)})")
            if filtered_8m:
                _render_exam_qa_cards(
                    filtered_8m,
                    marks=8,
                    key_prefix="8m",
                    expand_answers=not self_test,
                    on_expand_fn=_expand_single,
                )
            else:
                st.caption("No matching 8-mark questions.")


def render_transcript_tab(entries: List[Dict[str, Any]]) -> None:
    """Renders Tab 5: Interactive Transcript Explorer with search highlighting and AI deep-dive."""
    st.subheader("Interactive transcript explorer", anchor=False)
    search_ts = st.text_input(
        "Filter transcript by keyword",
        placeholder="Search keyword (e.g. neuron, gradient, architecture)…",
        key="ts_search_input",
    )
    filtered_entries = entries
    if search_ts:
        filtered_entries = [e for e in entries if search_ts.lower() in e["text"].lower()]
    st.caption(f"Showing {len(filtered_entries)} matching segment(s)")

    with st.container(height=360, border=True):
        for e_idx, e in enumerate(filtered_entries[:100]):
            raw_text = str(e.get("text", ""))
            safe_text = html.escape(raw_text)
            if search_ts.strip():
                pattern = re.compile(re.escape(html.escape(search_ts.strip())), re.IGNORECASE)
                safe_text = pattern.sub(lambda m: f"<mark class='ts-hl'>{m.group(0)}</mark>", safe_text)

            c_txt, c_actions = st.columns([4.2, 1.8], gap="small", vertical_alignment="center")
            with c_txt:
                st.markdown(
                    f"<a class='source-link-chip' href='{e.get('url','#')}' target='_blank'>[{e.get('start_str','00:00')}]</a> "
                    f"<span style='color:#cbd5e1; font-size:0.84rem;'>{safe_text}</span>",
                    unsafe_allow_html=True,
                )
            with c_actions:
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    if st.button("Seek", icon=":material/play_arrow:", key=f"ts_seek_{e_idx}", width="stretch"):
                        st.session_state.seek_seconds = int(e.get("start", 0))
                        st.session_state.show_video = True
                        st.rerun()
                with b2:
                    if st.button("Ask", icon=":material/chat:", key=f"ts_ask_{e_idx}", help="Ask AI Copilot about this segment", width="stretch"):
                        st.session_state.pending_prompt = (
                            f"Explain what the speaker is discussing at [{e.get('start_str','00:00')}]: \"{raw_text}\""
                        )
                        st.toast("Sent segment to AI Copilot!", icon="💬")
                        st.rerun()


def render_export_tab(metadata: Dict[str, Any], video_id: str) -> None:
    """Renders Tab 6: Multi-Format Study Export Studio with live previews."""
    st.subheader("Multi-format study export studio", anchor=False)
    st.caption("Preview and download your grounded Q&A transcripts, exam bank, and interactive study dossier.")

    html_data = export_to_interactive_html(
        metadata,
        video_id,
        st.session_state.summary,
        st.session_state.chat_history,
        quiz_items=st.session_state.quiz_data,
    )
    md_data = export_to_markdown(metadata, video_id, st.session_state.summary, st.session_state.chat_history)
    txt_data = export_to_text(metadata, video_id, st.session_state.summary, st.session_state.chat_history)
    json_data = export_to_json(metadata, video_id, st.session_state.summary, st.session_state.chat_history)

    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        with st.container(border=True):
            st.badge("Interactive Dossier", icon=":material/language:", color="blue")
            st.markdown("**Standalone HTML (.html)**")
            st.caption("Styled dark-mode study dossier with clickable YouTube timestamp citations.")
            st.download_button(
                "Download HTML",
                icon=":material/download:",
                data=html_data,
                file_name=f"study_dossier_{video_id}.html",
                mime="text/html",
                type="primary",
                width="stretch",
            )
    with r1_c2:
        with st.container(border=True):
            st.badge("Notes & Docs", icon=":material/description:", color="violet")
            st.markdown("**GitHub Markdown (.md)**")
            st.caption("Clean formatted notes ideal for Notion, Obsidian, or GitHub.")
            st.download_button(
                "Download Markdown",
                icon=":material/download:",
                data=md_data,
                file_name=f"chat_{video_id}.md",
                mime="text/markdown",
                width="stretch",
            )

    r2_c1, r2_c2 = st.columns(2, gap="medium")
    with r2_c1:
        with st.container(border=True):
            st.badge("Clean Q&A", icon=":material/article:", color="green")
            st.markdown("**Plain Text Q&A (.txt)**")
            st.caption("Contains strictly your questions and generated answers without clutter.")
            st.download_button(
                "Download Plain Text",
                icon=":material/download:",
                data=txt_data,
                file_name=f"chat_{video_id}.txt",
                mime="text/plain",
                width="stretch",
            )
    with r2_c2:
        with st.container(border=True):
            st.badge("Structured Data", icon=":material/data_object:", color="gray")
            st.markdown("**Session JSON (.json)**")
            st.caption("Full structured payload of metadata, timestamps, and conversation history.")
            st.download_button(
                "Download JSON",
                icon=":material/download:",
                data=json_data,
                file_name=f"chat_{video_id}.json",
                mime="application/json",
                width="stretch",
            )

    if st.session_state.get("exam_qa_data"):
        with st.container(border=True):
            st.badge("2M & 8M Exam Bank", icon=":material/school:", color="orange")
            st.markdown("**Exam Question & Answer Bank (.txt)**")
            st.caption("All generated 2-mark short answers and 8-mark long answers formatted for revision.")
            st.download_button(
                "Download Exam Q&A (.txt)",
                icon=":material/download:",
                data=export_exam_qa_to_text(st.session_state.exam_qa_data),
                file_name=f"exam_qa_{video_id}.txt",
                mime="text/plain",
                type="primary",
                width="stretch",
            )

    with st.expander("Preview plain text export", icon=":material/visibility:", expanded=False):
        st.code(txt_data or "Ask a question in AI Copilot to preview your Q&A export.", language="text")

