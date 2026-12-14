# 🎬 YouTube Video Transcript Q&A Assistant (RAG)

An enterprise-grade, end-to-end **Retrieval-Augmented Generation (RAG)** application that empowers users to ask natural language questions about any YouTube video and receive accurate, context-grounded answers with **exact clickable timestamp jump links**, video summaries, concept maps, interactive quizzes, and multi-format study exports.

Built with **Streamlit**, **FAISS**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, **Google Gemini API**, **`youtube-transcript-api`**, and an automated fallback to **`faster-whisper`** for videos without existing captions.

---

## 📂 Project Structure

```text
RAG/
├── README.md                  # Project description, setup guide, how to run, architecture.
├── requirements.txt           # List of all Python dependencies.
├── .env                       # Stores API keys and sensitive information (not pushed to GitHub).
├── .gitignore                 # Tells Git what files/folders to ignore.
├── config.yaml                # Configuration file for models, chunk size, DB settings, etc.
├── src/
│   ├── ingestion/             # Load data from YouTube transcripts, captions & Whisper audio.
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── chunking/              # Split text into small timestamp-preserving chunks.
│   │   ├── __init__.py
│   │   └── chunker.py
│   ├── embeddings/            # Convert text chunks into embeddings with LRU query caching.
│   │   ├── __init__.py
│   │   └── embedder.py
│   ├── vectordb/              # Handle vector database operations (FAISS cosine similarity).
│   │   ├── __init__.py
│   │   └── vector_store.py
│   ├── retrieval/             # Retrieve relevant chunks using similarity search & hybrid sampling.
│   │   ├── __init__.py
│   │   └── retriever.py
│   ├── prompts/               # Store prompt templates for Q&A, summaries, quizzes & concept maps.
│   │   ├── __init__.py
│   │   └── prompt_templates.py
│   ├── llm/                   # Handle LLM calls (Google Gemini streaming & studio synthesis).
│   │   ├── __init__.py
│   │   └── llm_client.py
│   ├── api/                   # API endpoints & UI route controllers.
│   │   ├── __init__.py
│   │   └── routes.py
│   └── utils/                 # Helper functions, config loader, logging & multi-format exporters.
│       ├── __init__.py
│       └── helpers.py
├── tests/                     # Unit tests and integration tests.
│   └── test_app.py
├── logs/                      # Log files for debugging and monitoring.
│   └── app.log
└── main.py                    # Entry point of the application.
```

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["YouTube URL or Video ID"] --> B{"Captions Available?"}
    B -- Yes --> C["src.ingestion.loader: YouTube Captions API"]
    B -- No --> D["src.ingestion.loader: yt-dlp + faster-whisper"]
    C --> E["Transcript Snippets with Timestamps"]
    D --> E
    E --> F["src.chunking.chunker: Timestamp-Preserving Chunker"]
    F --> G["src.embeddings.embedder: Sentence-Transformers all-MiniLM-L6-v2"]
    G --> H[("src.vectordb.vector_store: FAISS Vector Database")]
    
    I["User Natural Language Question"] --> J["src.embeddings.embedder: Query Embedding + LRU Cache"]
    J --> K["src.retrieval.retriever: Top-K Similarity & Hybrid Search"]
    H --> K
    K --> L["Retrieved Chunks + Timestamps"]
    
    L --> M["src.prompts.prompt_templates: Grounded Prompt Assembly"]
    I --> M
    M --> N["src.llm.llm_client: Google Gemini LLM"]
    N --> O["Context-Grounded Answer + Clickable Timestamps"]
```

---

## 🌟 Key Features

- **⚡ Modular 9-Layer RAG Pipeline**:
  - Clean separation of concerns across `ingestion`, `chunking`, `embeddings`, `vectordb`, `retrieval`, `prompts`, `llm`, `api`, and `utils`.
  - Centralized YAML configuration in `config.yaml` and structured logging in `logs/app.log`.
- **🎯 Exact Clickable Video Timestamps (`▶ Play [MM:SS]`)**:
  - Every retrieved excerpt and cited answer links directly to the specific second in the YouTube video.
- **🤖 Grounded AI with Google Gemini**:
  - Strict anti-hallucination prompting forces the model to ground every response strictly in the video transcript.
  - Supports `gemini-flash-lite-latest`, `gemini-3.5-flash-lite`, `gemini-flash-latest`, and `gemini-3.8-flash` with real-time streaming output.
- **🎙️ Seamless `faster-whisper` Fallback**:
  - If a video lacks captions or subtitles, the app automatically downloads the audio track and transcribes it locally using `faster-whisper`.
- **✨ 5-Tab Interactive Intelligence Workspace**:
  - **💬 AI Copilot**: Categorized prompt palette (Synthesize / Deep Dive / Apply), streaming grounded responses, and dynamic follow-up chips.
  - **🗺️ Concept Map & Radar**: Visual conceptual network map connecting core themes, accompanied by an interactive discussion density radar chart across the timeline.
  - **🎮 Gamified Quiz Arena**: Dynamically generated multiple-choice questions with instant scoring, feedback, and a `▶ Rewatch Proof Clip` button.
  - **📜 Transcript Explorer**: Live keyword search with timestamp jump links.
  - **📥 Export Studio**: Downloads to interactive standalone HTML Study Dossier (`.html`), Markdown (`.md`), Plain Text (`.txt`), and JSON (`.json`).

---

## 🚀 Getting Started

### 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key
Add your API key in `.env`:
```ini
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 4. Launch the Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Open your browser at `http://localhost:8501`.

---

## 🧪 Running Tests

```powershell
# Run the complete unit, integration & UI smoke test suite:
.\.venv\Scripts\pytest.exe tests/test_app.py

# Or run directly with Python:
.\.venv\Scripts\python.exe tests/test_app.py
```
