"""
Lexical baseline: rank the same candidate pool by query--document token overlap.

No extra dependencies. Fair comparison: same pool as embedding rerank, different ordering.
"""

from __future__ import annotations

import re

from src.schemas import Paper


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def rank_by_token_overlap(query: str, papers: list[Paper]) -> list[str]:
    """
    Score each paper by |query_tokens ∩ doc_tokens| where doc = title + abstract.
    Higher overlap first; ties broken by paper_id for reproducibility.
    """
    q_tokens = _tokens(query)
    if not q_tokens:
        return [p.paper_id for p in sorted(papers, key=lambda p: p.paper_id)]

    scored: list[tuple[int, str]] = []
    for p in papers:
        blob = f"{p.title} {p.abstract or ''}"
        overlap = len(q_tokens & _tokens(blob))
        scored.append((-overlap, p.paper_id))

    scored.sort(key=lambda t: (t[0], t[1]))
    return [pid for _, pid in scored]
