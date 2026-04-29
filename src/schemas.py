"""Shared data types for papers and ranked outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Paper:
    """Unified record from Semantic Scholar and/or arXiv."""

    paper_id: str
    title: str
    abstract: str | None
    year: int | None
    venue: str | None
    url: str | None
    source: str  # e.g. "semantic_scholar" | "arxiv"
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RankedPaper:
    """Single item returned to user / eval after rerank + summary."""

    paper: Paper
    score: float
    summary: str
