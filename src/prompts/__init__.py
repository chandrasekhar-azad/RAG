"""
Prompts package storing prompt templates and builders for RAG Q&A and AI study studios.
"""

from src.prompts.prompt_templates import (
    PALETTE_MAP,
    SUMMARY_PROMPT,
    SYSTEM_PROMPT,
    build_concept_map_prompt,
    build_qa_prompt,
    build_quiz_prompt,
    build_summary_prompt,
)

__all__ = [
    "SYSTEM_PROMPT",
    "SUMMARY_PROMPT",
    "PALETTE_MAP",
    "build_qa_prompt",
    "build_summary_prompt",
    "build_quiz_prompt",
    "build_concept_map_prompt",
]

