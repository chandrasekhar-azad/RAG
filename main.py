import html
import os
import streamlit as st
from dotenv import load_dotenv

# Load environment configuration
load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.api.routes import (
    index_youtube_video,
    init_session_state,
    persist_current_chat,
    render_concept_map_tab,
    render_copilot_tab,
    render_exam_qa_tab,
    render_export_tab,
    render_hero,
    render_quiz_tab,
    render_sidebar,
    render_timeline_landmarks,
    render_transcript_tab,
    render_video_player,
)
from src.llm.llm_client import RAGEngine
from src.utils.helpers import ENGINE_VERSION, apply_custom_css, logger


@st.cache_resource(show_spinner=False)
def get_cached_rag_engine(api_key: str, model_name: str, engine_version: str = ENGINE_VERSION) -> RAGEngine:
    """
    Singleton cached loader for RAGEngine across Streamlit reruns.
    `engine_version` is part of the cache key so updating models automatically refreshes cached engines.
    """
    return RAGEngine(api_key=api_key, model_name=model_name)


# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AskMyVideo",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load Design System & Session State ────────────────────────────────────────
apply_custom_css()
init_session_state()

# ── Sidebar Control Panel ─────────────────────────────────────────────────────
sidebar_settings = render_sidebar()

# ── Main Application Routing ──────────────────────────────────────────────────
if not st.session_state.transcript_data or not st.session_state.video_id:
    # State 1: Welcoming Hero Screen
    render_hero(
        lambda url: index_youtube_video(
            url,
            chunk_size=sidebar_settings["chunk_size"],
            chunk_overlap=sidebar_settings["chunk_overlap"],
            allow_whisper=sidebar_settings["allow_whisper"],
            preferred_lang=sidebar_settings["preferred_lang"],
        )
    )
else:
    # State 2: Active Multi-Feature Interactive Workspace
    t_data = st.session_state.transcript_data
    meta = t_data.get("metadata", {})
    vid = st.session_state.video_id
    video_title = meta.get("title", f"YouTube Video ({vid})")
    video_author = meta.get("author_name", "Unknown Channel")
    entries = t_data.get("entries", [])
    chunks = st.session_state.chunks

    # Top Workspace Header Banner
    safe_title = html.escape(str(video_title))
    safe_author = html.escape(str(video_author))
    st.markdown(
        f"""
    <div class="chat-topbar">
        <div class="chat-topbar-info">
            <span class="chat-topbar-badge">● Studio Ready</span>
            <div class="chat-topbar-title">{safe_title}</div>
            <span style="font-size:0.78rem; color:#94a3b8;">by {safe_author}</span>
        </div>
        <div style="font-size:0.75rem; color:#34d399; font-weight:600;">
            ✓✓ {len(chunks)} chunks indexed
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Studio Readiness Badges, Split View Toggle & 1-Click Batch Synthesizer
    c_status_left, c_split_col, c_status_right = st.columns([2.6, 1.1, 1.3], vertical_alignment="center")
    with c_status_left:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(
                "Concept map",
                icon=":material/check_circle:" if st.session_state.concept_map_data else ":material/radio_button_unchecked:",
                color="green" if st.session_state.concept_map_data else "gray",
            )
            st.badge(
                "Quiz",
                icon=":material/check_circle:" if st.session_state.quiz_data else ":material/radio_button_unchecked:",
                color="green" if st.session_state.quiz_data else "gray",
            )
            st.badge(
                "Exam Q&A",
                icon=":material/check_circle:" if st.session_state.exam_qa_data else ":material/radio_button_unchecked:",
                color="green" if st.session_state.exam_qa_data else "gray",
            )
            st.link_button(
                "YouTube",
                url=f"https://www.youtube.com/watch?v={vid}",
                icon=":material/open_in_new:",
            )
    with c_split_col:
        st.session_state.split_view = st.toggle(
            "Split view",
            value=st.session_state.get("split_view", False),
            help="Dock the video player beside the AI workspace tabs",
        )
    with c_status_right:
        if st.button("Generate all studios", icon=":material/bolt:", key="btn_gen_all_studios", type="primary", width="stretch"):
            with st.spinner("Synthesizing all AI study studios …"):
                try:
                    rag = get_cached_rag_engine(
                        api_key=sidebar_settings["api_key"],
                        model_name=sidebar_settings["model_name"],
                    )
                except Exception:
                    rag = RAGEngine(api_key="mock", model_name="gemini-flash-lite-latest")

                if not st.session_state.concept_map_data:
                    st.session_state.concept_map_data = rag.generate_concept_map(chunks)
                if not st.session_state.quiz_data:
                    st.session_state.quiz_data = rag.generate_quiz(chunks, num_questions=3)
                if not st.session_state.exam_qa_data:
                    st.session_state.exam_qa_data = rag.generate_exam_qa(chunks, num_2m=5, num_8m=3)

                cache = st.session_state.setdefault("indexed_videos_cache", {})
                if vid in cache:
                    cache[vid]["concept_map_data"] = st.session_state.concept_map_data
                    cache[vid]["quiz_data"] = st.session_state.quiz_data
                    cache[vid]["exam_qa_data"] = st.session_state.exam_qa_data
                persist_current_chat()
                logger.info("Synthesized all AI study studios for video %s.", vid)
                st.toast("All AI Study Studios ready!", icon="🚀")
            st.rerun()

    def _render_workspace_tabs() -> None:
        tabs = st.tabs([
            "💬 AI Copilot",
            "🗺️ Concept Map & Radar",
            "🎮 Quiz Arena",
            "📝 Exam Q&A (2M & 8M)",
            "📜 Transcript",
            "📥 Export",
        ])

        with tabs[0]:
            render_copilot_tab(
                vid,
                chunks,
                sidebar_settings["api_key"],
                sidebar_settings["model_name"],
                sidebar_settings["top_k"],
                get_cached_rag_engine,
            )

        with tabs[1]:
            render_concept_map_tab(
                vid,
                chunks,
                entries,
                sidebar_settings["api_key"],
                sidebar_settings["model_name"],
                get_cached_rag_engine,
            )

        with tabs[2]:
            render_quiz_tab(
                vid,
                chunks,
                sidebar_settings["api_key"],
                sidebar_settings["model_name"],
                get_cached_rag_engine,
            )

        with tabs[3]:
            render_exam_qa_tab(
                vid,
                chunks,
                sidebar_settings["api_key"],
                sidebar_settings["model_name"],
                get_cached_rag_engine,
            )

        with tabs[4]:
            render_transcript_tab(entries)

        with tabs[5]:
            render_export_tab(meta, vid)

    if st.session_state.get("split_view", False) and st.session_state.get("show_video", True):
        col_left, col_right = st.columns([1.1, 1.9], gap="large")
        with col_left:
            render_video_player(vid, seek_seconds=st.session_state.seek_seconds, in_split=True)
            render_timeline_landmarks(entries, count=4)
        with col_right:
            _render_workspace_tabs()
    else:
        render_timeline_landmarks(entries, count=5)
        render_video_player(vid, seek_seconds=st.session_state.seek_seconds)
        _render_workspace_tabs()

