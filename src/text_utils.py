"""Text normalization and strings used for embedding."""

from __future__ import annotations
import re


def normalize_query(text: str) -> str:
    """
    Normalize user query for API calls and embedding.
    Lowercase, strip ends, strip extra whitespace.
    """
    text = text.strip().lower()
    text = re.sub(r'\s+', ' ', text)
    return text


def paper_text_for_embedding(title: str, abstract: str | None) -> str:
    """
    Single string per paper for sentence-transformers.
    Prefer title + abstract. If abstract is missing, title only.
    """
    title = title.strip()
    parts: list[str] = [title]
    if abstract and abstract.strip():
        parts.append(abstract.strip())
    blob = " \n ".join(parts)
    return re.sub(r'\s+', ' ', blob).strip()

def normalize_title_key(title: str) -> str:
    """
    Cheap key for dedupe when DOI / arXiv ID is missing.
    Lowercase + collapse whitespace
    """
    return normalize_query(title)