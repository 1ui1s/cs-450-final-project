"""Extractive summaries from abstracts (no generative model required for v1)."""

from __future__ import annotations

import re

from src.schemas import Paper

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")  # split on sentence-final punctuation

def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def _first_sentence(text: str) -> str:
    text = _collapse_whitespace(text)
    if not text:
        return ""
    parts = _SENTENCE_SPLIT_RE.split(text, maxsplit=1)
    return parts[0].strip() if parts else text

def summarize_paper(paper: Paper, max_chars: int = 320) -> str:
    """
    V1 summary: first sentence of abstract, else title.
    Trims to max_chars to keep UI/CLI output consistent.
    """
    if paper.abstract and paper.abstract.strip():
        s = _first_sentence(paper.abstract)
    else:
        s = _collapse_whitespace(paper.title)
    
    if len(s) > max_chars:
        s = s[: max(0, max_chars - 1)].rstrip() + "..."
    return s
