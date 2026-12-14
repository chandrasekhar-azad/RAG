"""
Comprehensive Unit & Integration Tests (`tests/test_app.py`).
Covers:
  1. Configuration (`config.yaml`) & Logging (`logs/app.log`)
  2. Ingestion (`src.ingestion.loader`)
  3. Chunking (`src.chunking.chunker`)
  4. Embeddings (`src.embeddings.embedder`) & VectorDB (`src.vectordb.vector_store`)
  5. Retrieval (`src.retrieval.retriever`)
  6. Prompts (`src.prompts.prompt_templates`)
  7. LLM Client (`src.llm.llm_client`)
  8. Utilities & Exporters (`src.utils.helpers`)
  9. API Routes & Headless Streamlit UI Smoke Tests (`src.api.routes` & `main.py`)

Run with:
    pytest tests/test_app.py
    or:
    python tests/test_app.py
"""

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.api.routes import health_check_route
from src.chunking.chunker import TextChunker, chunk_transcript
from src.embeddings.embedder import get_cached_query_embedding, is_sentence_transformers_available
from src.ingestion.loader import (
    TranscriptLoader,
    extract_video_id,
    format_timestamp,
    get_youtube_timestamp_url,
)
from src.llm.llm_client import LLMClient, RAGEngine
from src.prompts.prompt_templates import (
    PALETTE_MAP,
    SUMMARY_PROMPT,
    SYSTEM_PROMPT,
    build_exam_qa_prompt,
    build_expand_exam_answer_prompt,
    build_qa_prompt,
)
from src.retrieval.retriever import (
    Retriever,
    build_rag_context,
    is_synthesis_query,
    retrieve_relevant_chunks,
)
from src.utils.helpers import (
    CONFIG,
    LOG_FILE_PATH,
    clear_all_chat_sessions,
    delete_chat_session,
    export_exam_qa_to_text,
    export_to_interactive_html,
    export_to_json,
    export_to_markdown,
    export_to_text,
    extract_json_payload,
    load_chat_session,
    load_config,
    list_chat_sessions,
    sample_chunks_uniformly,
    save_chat_session,
)
from src.vectordb.vector_store import TranscriptVectorStore, VectorStore

VIDEO_ID = "aircAruvnKk"


def _build_sample_entries(count: int = 30):
    entries = []
    for i in range(count):
        start = float(i * 8)
        entries.append({
            "text": f"Segment {i} explains neural networks, gradient descent, backpropagation, and time complexity.",
            "start": start,
            "duration": 7.5,
            "end": start + 7.5,
            "start_str": format_timestamp(start),
            "url": get_youtube_timestamp_url(VIDEO_ID, start),
        })
    return entries


def test_config_and_logging():
    cfg = load_config()
    assert "llm" in cfg and "chunking" in cfg and "vectordb" in cfg
    assert CONFIG["embeddings"]["model_name"] == "all-MiniLM-L6-v2"
    assert LOG_FILE_PATH.exists()


def test_ingestion_url_and_timestamp_utilities():
    urls = [
        ("https://www.youtube.com/watch?v=aircAruvnKk", "aircAruvnKk"),
        ("https://youtu.be/aircAruvnKk", "aircAruvnKk"),
        ("https://www.youtube.com/embed/aircAruvnKk", "aircAruvnKk"),
        ("https://www.youtube.com/shorts/aircAruvnKk", "aircAruvnKk"),
        ("aircAruvnKk", "aircAruvnKk"),
        ("https://www.youtube.com/watch?v=aircAruvnKk&feature=share", "aircAruvnKk"),
    ]
    for url, expected in urls:
        assert extract_video_id(url) == expected

    assert extract_video_id("") is None
    assert extract_video_id("https://google.com") is None
    assert extract_video_id("not_a_valid_id") is None

    assert format_timestamp(0) == "00:00"
    assert format_timestamp(59) == "00:59"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3665) == "01:01:05"
    assert get_youtube_timestamp_url("aircAruvnKk", 125.7) == "https://www.youtube.com/watch?v=aircAruvnKk&t=125s"

    loader = TranscriptLoader(preferred_lang="en")
    assert loader.preferred_lang == "en"


def test_chunking_module():
    assert chunk_transcript([], "test_id") == []

    short_entries = [
        {"text": "Short intro.", "start": 0.0, "duration": 2.0, "end": 2.0},
        {"text": "Short conclusion.", "start": 2.0, "duration": 3.0, "end": 5.0},
    ]
    short_chunks = chunk_transcript(short_entries, "test_id", target_chunk_words=100)
    assert len(short_chunks) == 1
    assert short_chunks[0]["text"] == "Short intro. Short conclusion."

    entries = _build_sample_entries(30)
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    chunks = chunker.chunk(entries, VIDEO_ID)
    assert len(chunks) > 1
    for c in chunks:
        assert "chunk_id" in c
        assert "text" in c
        assert "start_time" in c
        assert "end_time" in c
        assert "start_str" in c
        assert "end_str" in c
        assert "youtube_link" in c
        assert c["start_time"] <= c["end_time"]


def test_embeddings_vectordb_and_retrieval():
    assert is_sentence_transformers_available()
    entries = _build_sample_entries(30)
    chunks = chunk_transcript(entries, VIDEO_ID, target_chunk_words=60, overlap_words=10)

    vs = VectorStore()
    vs.build(chunks)

    query = "gradient descent and neural networks"
    retriever = Retriever(vs, top_k=3)
    results1 = retriever.retrieve(query)
    assert len(results1) == 3
    assert "similarity_score" in results1[0]

    # Verify LRU query embedding cache hit
    cached_vec = get_cached_query_embedding(vs.model_name, query)
    assert cached_vec is not None

    results2 = retrieve_relevant_chunks(vs, "Summarize the main chapters of this video", chunks=chunks, top_k=3)
    assert len(results2) >= 3
    assert is_synthesis_query("Give me an executive summary of the video")
    assert not is_synthesis_query("What learning rate was used?")

    ctx = build_rag_context(results1)
    assert "[Excerpt 1]" in ctx


def test_prompts_and_llm_client():
    assert "GROUNDING" in SYSTEM_PROMPT
    assert "Executive Synopsis" in SUMMARY_PROMPT
    assert "🎯 Synthesize" in PALETTE_MAP

    qa_prompt = build_qa_prompt("What is backpropagation?", "[Excerpt 1] Backprop computes gradients.")
    assert "What is backpropagation?" in qa_prompt

    entries = _build_sample_entries(24)
    chunks = chunk_transcript(entries, VIDEO_ID, target_chunk_words=60, overlap_words=10)
    llm = LLMClient(api_key="mock_key_for_testing", model_name="gemini-flash-lite-latest")

    quiz = llm.generate_quiz(chunks, num_questions=2)
    assert len(quiz) == 2
    assert "question" in quiz[0] and "options" in quiz[0] and "correct_index" in quiz[0]

    cmap = llm.generate_concept_map(chunks)
    assert "nodes" in cmap and len(cmap["nodes"]) > 0

    exam_prompt = build_exam_qa_prompt("[00:10] Backprop uses the chain rule.", num_2m=4, num_8m=2, detailed=True)
    assert "4" in exam_prompt and "2" in exam_prompt and "two_mark" in exam_prompt and "300–500 words" in exam_prompt

    expand_prompt = build_expand_exam_answer_prompt(
        "Explain backpropagation.",
        "It computes gradients.",
        marks=8,
        context_str="[00:10] Chain rule computes gradients.",
    )
    assert "8-Mark Detailed Essay Answer" in expand_prompt

    exam_qa = llm.generate_exam_qa(chunks, num_2m=3, num_8m=2, detailed=True)
    assert len(exam_qa["two_mark"]) == 3
    assert len(exam_qa["eight_mark"]) == 2
    assert "question" in exam_qa["two_mark"][0] and "answer" in exam_qa["two_mark"][0]
    assert exam_qa["two_mark"][0].get("detailed") is True
    assert "question" in exam_qa["eight_mark"][0] and "answer" in exam_qa["eight_mark"][0]
    assert exam_qa["eight_mark"][0].get("detailed") is True

    expanded_2m = llm.expand_exam_answer(
        exam_qa["two_mark"][0]["question"],
        exam_qa["two_mark"][0]["answer"],
        marks=2,
        retrieved_chunks=chunks[:2],
    )
    assert "Supporting Details from Video" in expanded_2m

    expanded_8m = llm.expand_exam_answer(
        exam_qa["eight_mark"][0]["question"],
        exam_qa["eight_mark"][0]["answer"],
        marks=8,
        retrieved_chunks=chunks[:3],
    )
    assert "Detailed Transcript Evidence" in expanded_8m

    exam_txt = export_exam_qa_to_text(exam_qa)
    assert "=== 2-MARK QUESTIONS ===" in exam_txt
    assert "=== 8-MARK QUESTIONS ===" in exam_txt

    assert extract_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert len(sample_chunks_uniformly(chunks, max_count=3)) <= 3


def test_exporters_and_api_routes():
    health = health_check_route()
    assert health["status"] == "healthy"

    mock_meta = {
        "title": "Deep Learning Fundamentals",
        "author_name": "Grant Sanderson",
        "video_url": f"https://www.youtube.com/watch?v={VIDEO_ID}",
    }
    history = [
        {"role": "user", "content": "What is backprop?"},
        {
            "role": "assistant",
            "content": "Backpropagation computes gradients.",
            "sources": [{"start_str": "02:10", "similarity_score": 0.88, "text": "Computing gradients via chain rule"}],
        },
    ]

    md = export_to_markdown(mock_meta, VIDEO_ID, "Summary test", history)
    assert "# 🎬 YouTube Video Q&A Notes" in md
    assert "Grant Sanderson" in md

    txt = export_to_text(mock_meta, VIDEO_ID, "Summary test", history)
    assert "[Q1]: What is backprop?" in txt
    assert "[A1]:\nBackpropagation computes gradients." in txt
    assert "YOUTUBE VIDEO Q&A REPORT" not in txt

    js = export_to_json(mock_meta, VIDEO_ID, "Summary test", history)
    assert f'"video_id": "{VIDEO_ID}"' in js

    html_out = export_to_interactive_html(mock_meta, VIDEO_ID, "Summary test", history)
    assert "<!DOCTYPE html>" in html_out
    assert "AskMyVideo Interactive Dossier" in html_out


def test_chat_history_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        hist_dir = Path(tmpdir)
        empty_id = save_chat_session(
            {"video_id": VIDEO_ID, "title": "Empty Chat", "chat_history": []},
            history_dir=hist_dir,
        )
        assert empty_id is None

        cid1 = save_chat_session(
            {
                "video_id": VIDEO_ID,
                "title": "Deep Learning Fundamentals",
                "author": "Grant Sanderson",
                "chat_history": [
                    {"role": "user", "content": "What is backpropagation?"},
                    {"role": "assistant", "content": "It computes gradients via chain rule."},
                ],
                "chunks": [{"chunk_id": 0, "text": "Chain rule gradients"}],
            },
            history_dir=hist_dir,
        )
        assert cid1 is not None

        cid2 = save_chat_session(
            {
                "video_id": "bZQun8Y4L2A",
                "title": "State of GPT",
                "author": "Andrej Karpathy",
                "chat_history": [
                    {"role": "user", "content": "Explain RLHF."},
                    {"role": "assistant", "content": "Reinforcement learning from human feedback."},
                ],
            },
            history_dir=hist_dir,
        )
        assert cid2 is not None

        sessions = list_chat_sessions(history_dir=hist_dir)
        assert len(sessions) == 2
        assert sessions[0]["chat_id"] == cid2
        assert sessions[1]["chat_id"] == cid1
        assert sessions[1]["question_count"] == 1

        loaded = load_chat_session(cid1, history_dir=hist_dir)
        assert loaded is not None
        assert loaded["title"] == "Deep Learning Fundamentals"
        assert len(loaded["chat_history"]) == 2
        assert loaded["chunks"][0]["text"] == "Chain rule gradients"

        assert delete_chat_session(cid1, history_dir=hist_dir) is True
        assert load_chat_session(cid1, history_dir=hist_dir) is None
        assert len(list_chat_sessions(history_dir=hist_dir)) == 1

        cleared = clear_all_chat_sessions(history_dir=hist_dir)
        assert cleared == 1
        assert list_chat_sessions(history_dir=hist_dir) == []


def test_streamlit_main_ui_smoke():
    from streamlit.testing.v1 import AppTest

    main_path = str(ROOT / "main.py")
    at = AppTest.from_file(main_path, default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "AskMyVideo" in md_text

    # Test loaded video state with all 5 tabs
    entries = _build_sample_entries(30)
    chunks = chunk_transcript(entries, VIDEO_ID, target_chunk_words=60, overlap_words=10)
    data = {
        "entries": entries,
        "full_text": " ".join(e["text"] for e in entries),
        "source": "test",
        "metadata": {"title": "Smoke Test Video", "author_name": "Test Author"},
    }
    at_loaded = AppTest.from_file(main_path, default_timeout=90)
    at_loaded.session_state["transcript_data"] = data
    at_loaded.session_state["chunks"] = chunks
    at_loaded.session_state["video_id"] = VIDEO_ID
    at_loaded.run()
    assert not at_loaded.exception, [e.value for e in at_loaded.exception]
    assert len(at_loaded.tabs) == 6


if __name__ == "__main__":
    t0 = time.time()
    test_config_and_logging()
    test_ingestion_url_and_timestamp_utilities()
    test_chunking_module()
    test_embeddings_vectordb_and_retrieval()
    test_prompts_and_llm_client()
    test_exporters_and_api_routes()
    test_chat_history_persistence()
    test_streamlit_main_ui_smoke()
    print(f"\n[SUCCESS] All tests in tests/test_app.py passed in {time.time() - t0:.2f}s!")

