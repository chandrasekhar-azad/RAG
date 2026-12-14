"""
Prompt templates for grounded RAG Q&A, video summaries, quizzes, and concept maps (`src/prompts/prompt_templates.py`).
"""

from typing import Dict, List, Tuple

SYSTEM_PROMPT = """You are an expert YouTube Video Transcript Q&A Assistant.
Your task is to provide clear, accurate, and context-grounded answers using the video transcript excerpts.

CRITICAL INSTRUCTIONS:
1. GROUNDING & ADAPTIVE SYNTHESIS:
   - Ground all insights, explanations, and concepts strictly in the provided transcript excerpts.
   - For specific factual questions, answer using the relevant excerpts. Only if a topic is completely absent from all excerpts, state: "The provided video transcript does not contain information to answer this question."
   - For application, structuring, or synthesis requests (such as creating an actionable step-by-step playbook, explaining how to implement concepts in practice, providing an executive summary, or explaining complex ideas simply): DO NOT refuse by saying the transcript lacks a playbook or guide. Instead, actively synthesize the principles, methods, and trade-offs taught in the excerpts into the requested format (such as numbered actionable steps or practical engineering advice), grounding each point with exact timestamp citations [MM:SS].
2. NO PROMPT META-COMMENTARY:
   - Answer directly. Do NOT start or pad your response with prompt-related preambles or meta-comments such as "Based on the provided video transcript excerpts...", "According to the transcript...", or "Here is a structured executive summary...". Jump straight into the answer content.
3. TIMESTAMPS: Whenever you refer to an idea, technique, concept, or section from the video, cite the timestamp in square brackets, e.g. [02:15] or [14:30], using the timestamps provided in the context chunks.
4. FORMATTING: Structure your response cleanly using markdown, bold headers, and bullet points where appropriate for readability.
5. TONE: Be helpful, objective, and precise.
"""

SUMMARY_PROMPT = """You are an expert content synthesizer.
Analyze the following YouTube video transcript and produce a comprehensive, structured summary:

1. 🎯 **Executive Synopsis**: A 2-3 sentence overview of what the video covers and its primary goal.
2. 💡 **Key Takeaways & Concepts**: 4-6 bullet points highlighting the core ideas, lessons, or takeaways.
3. ⏱️ **Timestamped Timeline / Chapters**: A chronological outline with timestamp citations [MM:SS] showing where key topics are discussed.
4. 🏁 **Conclusion**: The concluding message or call to action from the speaker.

Base your summary strictly on the transcript below.
"""

PALETTE_MAP: Dict[str, List[Tuple[str, str]]] = {
    "🎯 Synthesize": [
        (
            "🎯 Executive summary of this video",
            "Synthesize a structured executive summary of this video, highlighting the main purpose, key concepts, and core takeaways citing timestamps [MM:SS].",
        ),
        (
            "⏱️ Breakdown of major chapters",
            "Break down the major chapters and chronological progression of this video into a timestamped outline with concise explanations citing timestamps [MM:SS].",
        ),
        (
            "🏁 Final conclusions & core thesis",
            "What is the speaker's core thesis, main conclusion, and key advice in this video? Ground your answer with timestamps [MM:SS].",
        ),
    ],
    "🔍 Deep Dive": [
        (
            "🧠 Explain the hardest idea simply",
            "Identify the most complex or advanced idea discussed in this video, and explain it simply and intuitively using analogies and transcript citations [MM:SS].",
        ),
        (
            "🧐 What unstated assumptions are made?",
            "Based on the discussions in the video, what background assumptions, prerequisites, or context does the speaker assume the audience already knows? Cite timestamps [MM:SS].",
        ),
        (
            "⚠️ What are the main caveats & limitations?",
            "What are the key limitations, edge cases, trade-offs (e.g. time/space complexity), or caveats highlighted in this video? Cite timestamps [MM:SS].",
        ),
    ],
    "💼 Apply & Implement": [
        (
            "💼 Create an actionable 5-step playbook",
            "Based on the concepts and lessons taught in this video, synthesize an actionable 5-step playbook for applying or mastering these concepts in practice. Structure each step clearly and cite relevant timestamps [MM:SS].",
        ),
        (
            "🛠️ How do I implement these concepts in practice?",
            "Based on the lessons in this video, explain how to implement, use, or choose between these concepts in real-world software engineering or practical problem-solving. Cite relevant timestamps [MM:SS].",
        ),
        (
            "📊 What are the key formulas or terms?",
            "Extract and define the key technical terms, formulas, Big-O complexities, and core definitions introduced in this video, citing timestamps [MM:SS].",
        ),
    ],
}


def build_qa_prompt(query: str, context_str: str) -> str:
    """Builds the grounded Q&A user prompt with retrieved transcript context."""
    query_lower = query.lower()
    is_synthesis = any(
        k in query_lower
        for k in [
            "summar", "overview", "chapter", "breakdown", "thesis",
            "conclusion", "playbook", "takeaway", "what is this video about",
            "hardest idea", "synthesize", "key concept", "assumptions", "caveats",
            "implement", "practice", "step", "steps", "actionable", "guide",
        ]
    )
    instruction = (
        "Synthesize a comprehensive, actionable, and well-structured answer across these chronological excerpts citing relevant timestamps [MM:SS]. Start directly with the answer without any introductory meta-commentary."
        if is_synthesis
        else "Provide a direct, grounded answer citing relevant timestamps [MM:SS] without any introductory meta-commentary."
    )

    return f"""Here are the retrieved transcript excerpts from the YouTube video:

--- TRANSCRIPT EXCERPTS ---
{context_str}
--- END EXCERPTS ---

USER QUESTION:
{query}

{instruction}"""


def build_summary_prompt(text_for_summary: str) -> str:
    """Builds the structured video summary prompt."""
    return f"""{SUMMARY_PROMPT}

--- VIDEO TRANSCRIPT ---
{text_for_summary}
--- END TRANSCRIPT ---
"""


def build_quiz_prompt(context_snippets: str, num_questions: int = 3) -> str:
    """Builds the prompt for generating conceptual multiple-choice quiz questions."""
    return f"""You are an educational quiz designer. Based ONLY on the following video excerpts, generate {num_questions} high-quality, conceptual multiple-choice questions.

Return STRICTLY a JSON array with no markdown conversational text:
[
  {{
    "id": 1,
    "question": "Question text here?",
    "options": [
      "Option A text",
      "Option B text",
      "Option C text",
      "Option D text"
    ],
    "correct_index": 0,
    "explanation": "Clear explanation referencing the video insight [MM:SS]",
    "timestamp_str": "01:23",
    "timestamp_sec": 83
  }}
]

--- VIDEO EXCERPTS ---
{context_snippets}
--- END EXCERPTS ---
"""


def build_concept_map_prompt(context_snippets: str) -> str:
    """Builds the prompt for extracting a conceptual network map."""
    return f"""Analyze the video transcript excerpts and build a conceptual network map of 6 to 8 core concepts and how they relate.
Return STRICTLY a JSON object:
{{
  "nodes": [
    {{
      "id": "c1",
      "label": "Concept Name",
      "category": "Foundation",
      "timestamp_str": "00:45",
      "timestamp_sec": 45,
      "description": "Brief 1-line description"
    }}
  ],
  "edges": [
    {{
      "source": "c1",
      "target": "c2",
      "relation": "leads to"
    }}
  ]
}}

--- VIDEO EXCERPTS ---
{context_snippets}
--- END EXCERPTS ---
"""


def build_exam_qa_prompt(
    context_snippets: str,
    num_2m: int = 5,
    num_8m: int = 3,
    detailed: bool = True,
) -> str:
    """Builds the prompt for generating university/exam-style 2-mark and 8-mark Q&A pairs."""
    if detailed:
        two_mark_spec = (
            f"- {num_2m} **2-Mark Questions** (`two_mark`): conceptual, definition, or principle questions. "
            "Write a **detailed yet focused 2-mark model answer** (70–120 words) structured with:\n"
            "  * **Definition / Core Idea:** Clear, accurate academic statement.\n"
            "  * **Key Mechanism / Points:** 2–3 crisp bullet points explaining how/why it works.\n"
            "  * **Example / Significance:** Brief concrete illustration or role from the video with timestamp citations [MM:SS]."
        )
        eight_mark_spec = (
            f"- {num_8m} **8-Mark Questions** (`eight_mark`): comprehensive analytical, architectural, or essay-style questions. "
            "Write an **exhaustive, textbook-grade 8-mark model answer** (300–500 words) structured with numbered markdown sections:\n"
            "  1. **Introduction & Definition:** Context, motivation, and formal framing.\n"
            "  2. **Core Architecture / Mechanism (Step-by-Step):** Deep technical breakdown, workflow, formulas, or key principles taught in the video.\n"
            "  3. **Concrete Examples & Practical Insights:** Specific examples, numbers, or case studies from the lecture.\n"
            "  4. **Advantages, Limitations & Trade-offs:** Critical analysis, edge cases, or comparisons.\n"
            "  5. **Conclusion & Key Takeaway:** Concise synthesis tying the concept back to the overall topic, citing timestamps [MM:SS] throughout."
        )
    else:
        two_mark_spec = (
            f"- {num_2m} short-answer **2-Mark Questions** (`two_mark`): crisp conceptual, definition, or key-fact questions "
            "with concise, direct 2-4 sentence model answers citing timestamps [MM:SS]."
        )
        eight_mark_spec = (
            f"- {num_8m} long-answer **8-Mark Questions** (`eight_mark`): comprehensive analytical or descriptive questions "
            "with well-structured, detailed multi-section model answers citing timestamps [MM:SS]."
        )

    return f"""You are an expert university examiner, subject-matter specialist, and educator.
Based STRICTLY on the following YouTube video transcript excerpts, generate exam-style questions and thorough, high-scoring model answers:
{two_mark_spec}
{eight_mark_spec}

CRITICAL RULES:
- Ground every fact, mechanism, term, and example in the provided transcript excerpts and cite timestamps [MM:SS].
- Do NOT include any meta-commentary such as "Based on the provided transcript..." or "According to the video excerpts...". Write direct, exam-ready academic answers.

Return STRICTLY a valid JSON object with no markdown conversational text outside the JSON:
{{
  "two_mark": [
    {{
      "id": 1,
      "question": "Define ... / Explain why ...?",
      "answer": "**Definition:** ...\\n- **Key Point 1:** ...\\n- **Example / Significance:** ... [01:15]",
      "timestamp_str": "01:15",
      "timestamp_sec": 75
    }}
  ],
  "eight_mark": [
    {{
      "id": 1,
      "question": "Explain in detail ... / Analyze the architecture, working, and trade-offs of ...",
      "answer": "**1. Introduction & Definition:** ...\\n\\n**2. Core Mechanism & Working:** ...\\n\\n**3. Concrete Examples from Lecture:** ...\\n\\n**4. Advantages, Limitations & Trade-offs:** ...\\n\\n**5. Conclusion:** ... [04:30]",
      "timestamp_str": "04:30",
      "timestamp_sec": 270
    }}
  ]
}}

--- VIDEO EXCERPTS ---
{context_snippets}
--- END EXCERPTS ---
"""


def build_expand_exam_answer_prompt(
    question: str,
    current_answer: str,
    marks: int,
    context_str: str,
) -> str:
    """Builds a prompt to intelligently expand an existing 2-mark or 8-mark answer using retrieved RAG context."""
    if marks <= 2:
        target_guide = """Expand this into a **comprehensive, high-scoring 2-Mark Detailed Model Answer** (around 100–150 words) structured cleanly with:
- **Formal Definition / Core Concept:** Clear, precise statement.
- **Key Mechanics & Supporting Points:** 2–4 concise technical bullets grounded in the video.
- **Concrete Example / Exam Takeaway:** A brief example or key distinction that earns full marks, with timestamp citations [MM:SS]."""
    else:
        target_guide = """Expand this into an **exhaustive, textbook-quality 8-Mark Detailed Essay Answer** (around 400–600 words) structured cleanly with:
1. **Introduction & Formal Definition:** Problem statement, context, and precise definition.
2. **Detailed Architecture / Step-by-Step Mechanism:** Deep technical explanation of how it works, including any formulas, stages, or algorithms discussed.
3. **Illustrative Examples & Evidence from the Video:** Specific scenarios, metrics, or analogies from the excerpts.
4. **Advantages, Limitations & Engineering Trade-offs:** Critical evaluation, edge cases, and comparisons.
5. **Conclusion & Summary Takeaway:** Clear synthesis of why this matters, with exact timestamp citations [MM:SS] throughout."""

    return f"""You are an expert academic tutor and examiner.
Expand and enrich the following {marks}-mark exam answer using ALL relevant technical details, examples, and reasoning from the retrieved video transcript excerpts below.

{target_guide}

CRITICAL RULES:
- Ground every claim strictly in the provided transcript excerpts.
- Do NOT include meta-commentary such as "Based on the provided excerpts..." or "Here is an expanded answer...". Output ONLY the expanded academic answer directly.

EXAM QUESTION ({marks} Marks):
{question}

EXISTING BRIEF ANSWER:
{current_answer}

--- RETRIEVED TRANSCRIPT EXCERPTS ---
{context_str}
--- END EXCERPTS ---
"""

