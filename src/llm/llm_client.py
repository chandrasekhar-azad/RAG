"""
LLM client module (`src/llm/llm_client.py`) integrating Google Gemini API
for context-grounded Q&A, summaries, quizzes, and concept maps with timestamp citations.
"""

import os
from typing import Any, Dict, Generator, List, Optional

try:
    from google import genai
    from google.genai import types as genai_types

    GENAI_NEW_SDK = True
except ImportError:
    GENAI_NEW_SDK = False

GENAI_LEGACY_SDK = False
legacy_genai = None
if not GENAI_NEW_SDK:
    try:
        import google.generativeai as legacy_genai

        GENAI_LEGACY_SDK = True
    except ImportError:
        GENAI_LEGACY_SDK = False

from src.prompts.prompt_templates import (
    SYSTEM_PROMPT,
    build_concept_map_prompt,
    build_exam_qa_prompt,
    build_expand_exam_answer_prompt,
    build_qa_prompt,
    build_quiz_prompt,
    build_summary_prompt,
)
from src.retrieval.retriever import build_rag_context
from src.utils.helpers import (
    DEFAULT_MODEL,
    KNOWN_WORKING_MODELS,
    MODEL_ALIASES,
    extract_json_payload,
    logger,
    sample_chunks_uniformly,
)


def fallback_quiz(sample_chunks: List[Dict[str, Any]], num_questions: int = 3) -> List[Dict[str, Any]]:
    """Generates offline fallback quiz items from sample chunks."""
    quiz = []
    for idx in range(min(num_questions, len(sample_chunks))):
        c = sample_chunks[idx]
        t_sec = float(c.get("start_time", 0))
        t_str = c.get("start_str", "00:00")
        words = c.get("text", "the key concept").split()
        concept_preview = " ".join(words[:10]) + "..."
        quiz.append({
            "id": idx + 1,
            "question": f"Around timestamp [{t_str}], what core idea is presented?",
            "options": [
                f"Understanding {concept_preview}",
                "A casual introductory greeting with no lesson content",
                "A commercial sponsor interruption",
                "An unrelated discussion about hardware benchmarks",
            ],
            "correct_index": 0,
            "explanation": f"The video explicitly addresses this around [{t_str}]: \"{concept_preview}\"",
            "timestamp_str": t_str,
            "timestamp_sec": int(t_sec),
        })
    return quiz


def fallback_concept_map(sample_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generates offline fallback concept nodes and edges from sample chunks."""
    nodes = []
    edges = []
    for idx in range(min(6, len(sample_chunks))):
        c = sample_chunks[idx]
        nid = f"c{idx+1}"
        words = c.get("text", "").split()
        label = " ".join(words[:3]).capitalize() if words else f"Topic {idx+1}"
        nodes.append({
            "id": nid,
            "label": label[:24],
            "category": "Topic",
            "timestamp_str": c.get("start_str", "00:00"),
            "timestamp_sec": int(c.get("start_time", 0)),
            "description": c.get("text", "")[:90] + "...",
        })
        if idx > 0:
            edges.append({
                "source": f"c{idx}",
                "target": nid,
                "relation": "leads to",
            })
    return {"nodes": nodes, "edges": edges}


def fallback_exam_qa(
    sample_chunks: List[Dict[str, Any]],
    num_2m: int = 5,
    num_8m: int = 3,
    detailed: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generates offline fallback 2-mark and 8-mark exam Q&A pairs from sample chunks."""
    two_mark: List[Dict[str, Any]] = []
    eight_mark: List[Dict[str, Any]] = []
    if not sample_chunks:
        return {"two_mark": two_mark, "eight_mark": eight_mark}

    for idx in range(num_2m):
        c = sample_chunks[idx % len(sample_chunks)]
        t_str = c.get("start_str", "00:00")
        t_sec = int(float(c.get("start_time", 0)))
        snippet = c.get("text", "").strip()
        short_snippet = " ".join(snippet.split()[:28])
        answer = (
            f"**Definition / Core Idea:** {short_snippet} [{t_str}]\n"
            f"- **Key Mechanism:** Focuses on the foundational principles explained at [{t_str}].\n"
            f"- **Significance:** Essential building block connecting surrounding concepts in this segment."
            if detailed
            else f"{short_snippet}... [{t_str}]"
        )
        two_mark.append({
            "id": idx + 1,
            "question": f"Define and explain the key concept introduced around [{t_str}].",
            "answer": answer,
            "timestamp_str": t_str,
            "timestamp_sec": t_sec,
            "detailed": detailed,
        })

    for idx in range(num_8m):
        c = sample_chunks[(idx * 2) % len(sample_chunks)]
        t_str = c.get("start_str", "00:00")
        t_sec = int(float(c.get("start_time", 0)))
        snippet = c.get("text", "").strip()
        next_c = sample_chunks[(idx * 2 + 1) % len(sample_chunks)]
        next_str = next_c.get("start_str", t_str)
        next_snippet = next_c.get("text", "").strip()
        answer = (
            f"**1. Introduction & Definition:** {snippet[:220]} [{t_str}]\n\n"
            f"**2. Core Architecture & Mechanism:** {snippet}\n\n"
            f"**3. Extended Context & Examples:** {next_snippet} [{next_str}]\n\n"
            f"**4. Practical Trade-offs & Considerations:** Balancing accuracy, efficiency, and clarity as emphasized between [{t_str}] and [{next_str}].\n\n"
            f"**5. Conclusion:** Synthesizes the main technical lesson introduced at [{t_str}]."
            if detailed
            else (
                f"**1. Core Concept:** {snippet[:180]} [{t_str}]\n\n"
                f"**2. Key Details:** {snippet}\n\n"
                f"**3. Summary:** Review the segment at [{t_str}] for full context."
            )
        )
        eight_mark.append({
            "id": idx + 1,
            "question": f"Discuss in detail the methodology, examples, and trade-offs covered around [{t_str}].",
            "answer": answer,
            "timestamp_str": t_str,
            "timestamp_sec": t_sec,
            "detailed": detailed,
        })

    return {"two_mark": two_mark, "eight_mark": eight_mark}


class RAGEngine:
    """
    LLM Client & RAG Engine that coordinates context assembly, prompt construction,
    and calls Google Gemini for grounded generation with active model caching.
    """

    def __init__(self, api_key: Optional[str] = None, model_name: str = DEFAULT_MODEL):
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        ).strip()
        self.model_name = model_name
        self._active_model: Optional[str] = None

        if not self.api_key:
            raise ValueError(
                "Gemini API Key is required. Please set GEMINI_API_KEY environment variable or provide it in the UI."
            )

        if not self.api_key.lower().startswith("mock"):
            if not os.environ.get("GEMINI_API_KEY"):
                os.environ["GEMINI_API_KEY"] = self.api_key

        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Initializes modern or legacy Gemini clients using the API key."""
        if self.api_key.lower().startswith("mock"):
            self._client = None
            return

        if GENAI_NEW_SDK:
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

        if GENAI_LEGACY_SDK:
            try:
                legacy_genai.configure(api_key=self.api_key)
            except Exception:
                pass

        if not self.api_key.lower().startswith("mock") and not self._client and not GENAI_LEGACY_SDK:
            raise RuntimeError("No Google Gemini SDK found. Please install google-genai or google-generativeai.")

    def _get_models_to_try(self) -> List[str]:
        """
        Builds prioritized list of models to try, resolving aliases first and prioritizing
        verified active model to eliminate repetitive fallback latency.
        """
        models = []
        if self._active_model:
            models.append(self._active_model)

        resolved = MODEL_ALIASES.get(self.model_name, self.model_name)
        if resolved not in models:
            models.append(resolved)

        if self.model_name not in models:
            models.append(self.model_name)

        for m in KNOWN_WORKING_MODELS:
            if m not in models:
                models.append(m)

        return models

    def build_rag_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks into a clear, timestamp-annotated context block."""
        return build_rag_context(retrieved_chunks)

    def generate_answer_stream(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, None]:
        """
        Streams answer tokens from Gemini based on retrieved transcript chunks.
        Includes automatic fallback to alternative active models if the selected model fails.
        """
        context_str = self.build_rag_context(retrieved_chunks)
        user_content = build_qa_prompt(query, context_str)

        if not self._client and not GENAI_LEGACY_SDK:
            yield "Gemini API client is not configured or an invalid mock key was provided."
            return

        models_to_try = self._get_models_to_try()
        last_error = None
        model_errors: List[str] = []

        for current_model in models_to_try:
            if GENAI_NEW_SDK and self._client:
                try:
                    response = self._client.models.generate_content_stream(
                        model=current_model,
                        contents=user_content,
                        config=genai_types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=0.2,
                        ),
                    )
                    has_tokens = False
                    for chunk in response:
                        if chunk.text:
                            has_tokens = True
                            yield chunk.text
                    if has_tokens:
                        self._active_model = current_model
                        logger.info("Streamed answer successfully using model '%s'.", current_model)
                        return
                except Exception as e:
                    last_error = e
                    model_errors.append(f"{current_model}: {str(e)[:160]}")

            if GENAI_LEGACY_SDK:
                try:
                    model = legacy_genai.GenerativeModel(
                        model_name=current_model,
                        system_instruction=SYSTEM_PROMPT,
                        generation_config={"temperature": 0.2},
                    )
                    response = model.generate_content(user_content, stream=True)
                    has_tokens = False
                    for chunk in response:
                        if chunk.text:
                            has_tokens = True
                            yield chunk.text
                    if has_tokens:
                        self._active_model = current_model
                        return
                except Exception as e:
                    last_error = e
                    model_errors.append(f"{current_model} (legacy SDK): {str(e)[:160]}")

        if last_error:
            logger.error("All Gemini models failed for query '%s': %s", query, model_errors)
            raise RuntimeError(
                "All Gemini models failed. Check your API key, quota, and model availability.\n"
                + "\n".join(f"- {msg}" for msg in model_errors)
            ) from last_error

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generates full non-streaming answer string."""
        return "".join(self.generate_answer_stream(query, retrieved_chunks, chat_history))

    def _execute_gemini_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Helper to invoke Gemini across available SDKs with automatic model fallback and active caching."""
        if not self._client and not GENAI_LEGACY_SDK:
            return ""
        models_to_try = self._get_models_to_try()

        for current_model in models_to_try:
            if GENAI_NEW_SDK and self._client:
                try:
                    cfg = genai_types.GenerateContentConfig(
                        temperature=temperature,
                        system_instruction=system_prompt if system_prompt else None,
                    )
                    response = self._client.models.generate_content(
                        model=current_model,
                        contents=prompt,
                        config=cfg,
                    )
                    if response and response.text:
                        self._active_model = current_model
                        return response.text
                except Exception:
                    pass

            if GENAI_LEGACY_SDK:
                try:
                    model = legacy_genai.GenerativeModel(
                        model_name=current_model,
                        system_instruction=system_prompt if system_prompt else None,
                        generation_config={"temperature": temperature},
                    )
                    response = model.generate_content(prompt)
                    if response and response.text:
                        self._active_model = current_model
                        return response.text
                except Exception:
                    pass

        return ""

    def generate_summary(self, full_transcript_text: str, chunks: List[Dict[str, Any]]) -> str:
        """Generates structured video overview with highlights and timestamped outline."""
        sample_chunks = sample_chunks_uniformly(chunks, max_count=24)
        digest_lines = [f"[{c.get('start_str','00:00')}] {c.get('text','')[:150]}..." for c in sample_chunks]
        prompt = build_summary_prompt("\n".join(digest_lines))
        res = self._execute_gemini_text(prompt, temperature=0.3)
        return res if res else "Summary generation currently unavailable."

    def generate_quiz(self, chunks: List[Dict[str, Any]], num_questions: int = 3) -> List[Dict[str, Any]]:
        """Generates interactive multiple-choice quiz questions strictly based on the transcript."""
        sample_chunks = sample_chunks_uniformly(chunks, max_count=24)
        context_snippets = "\n".join(
            [f"[{c.get('start_str', '00:00')}] {c.get('text', '')[:160]}" for c in sample_chunks]
        )
        prompt = build_quiz_prompt(context_snippets, num_questions=num_questions)
        raw = self._execute_gemini_text(prompt, temperature=0.2)
        parsed = extract_json_payload(raw)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed

        return fallback_quiz(sample_chunks, num_questions=num_questions)

    def generate_concept_map(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extracts key conceptual nodes and their thematic links to render a visual Mind Map."""
        sample_chunks = sample_chunks_uniformly(chunks, max_count=24)
        context_snippets = "\n".join(
            [f"[{c.get('start_str', '00:00')}] {c.get('text', '')[:130]}" for c in sample_chunks]
        )
        prompt = build_concept_map_prompt(context_snippets)
        raw = self._execute_gemini_text(prompt, temperature=0.2)
        parsed = extract_json_payload(raw)
        if isinstance(parsed, dict) and "nodes" in parsed and len(parsed["nodes"]) > 0:
            return parsed

        return fallback_concept_map(sample_chunks)

    def generate_exam_qa(
        self,
        chunks: List[Dict[str, Any]],
        num_2m: int = 5,
        num_8m: int = 3,
        detailed: bool = True,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Generates exam-style 2-mark and 8-mark questions and model answers from the transcript."""
        sample_chunks = sample_chunks_uniformly(chunks, max_count=24)
        context_snippets = "\n".join(
            [f"[{c.get('start_str', '00:00')}] {c.get('text', '')[:550]}" for c in sample_chunks]
        )
        prompt = build_exam_qa_prompt(context_snippets, num_2m=num_2m, num_8m=num_8m, detailed=detailed)
        raw = self._execute_gemini_text(prompt, temperature=0.25)
        parsed = extract_json_payload(raw)
        if isinstance(parsed, dict):
            two_mark = parsed.get("two_mark")
            eight_mark = parsed.get("eight_mark")
            if isinstance(two_mark, list) and isinstance(eight_mark, list) and (two_mark or eight_mark):
                for item in two_mark:
                    if isinstance(item, dict):
                        item["detailed"] = detailed
                for item in eight_mark:
                    if isinstance(item, dict):
                        item["detailed"] = detailed
                return {"two_mark": two_mark, "eight_mark": eight_mark}

        return fallback_exam_qa(sample_chunks, num_2m=num_2m, num_8m=num_8m, detailed=detailed)

    def expand_exam_answer(
        self,
        question: str,
        current_answer: str,
        marks: int,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """Intelligently expands an existing 2-mark or 8-mark answer using retrieved RAG context."""
        context_str = self.build_rag_context(retrieved_chunks)
        prompt = build_expand_exam_answer_prompt(
            question=question,
            current_answer=current_answer,
            marks=marks,
            context_str=context_str,
        )
        expanded = self._execute_gemini_text(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.25)
        if expanded and expanded.strip():
            return expanded.strip()

        # Offline / mock fallback synthesizing retrieved chunks into a detailed structure
        excerpts_text = "\n".join(
            f"- **[{c.get('start_str', '00:00')}]** {c.get('text', '').strip()}"
            for c in retrieved_chunks[:4]
            if c.get("text")
        )
        if marks <= 2:
            return (
                f"**Formal Definition & Core Idea:** {current_answer.strip()}\n\n"
                f"**Supporting Details from Video:**\n{excerpts_text or '- Refer to the video segment for complete explanation.'}"
            )
        return (
            f"**1. Core Overview:** {current_answer.strip()}\n\n"
            f"**2. Detailed Transcript Evidence & Explanation:**\n{excerpts_text or '- Refer to the video segments for detailed explanation.'}\n\n"
            f"**3. Key Takeaway:** Integrates all retrieved lecture segments into an exam-ready structure."
        )


LLMClient = RAGEngine

