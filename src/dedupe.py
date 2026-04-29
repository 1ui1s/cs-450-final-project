"""Merge lists of papers and remove duplicates."""

from __future__ import annotations

from src.schemas import Paper
from src.text_utils import normalize_title_key

def _primary_id(p: Paper) -> str | None:
    # Prefer stable IDs if they exist
    if p.paper_id:
        return p.paper_id
    return None


def merge_dedupe(papers: list[Paper]) -> list[Paper]:
    """
    Dedupe strategy (v1):
        1. Exact match on paper_id (preferred)
        2. Else, normalized title key match.

    Keeps the first seen instance; if later duplicates have an abstract and the kept
    one does not, we merge in the abstract (same for url/year/venue when missing).
    """
    by_id: dict[str, Paper] = {}
    by_title: dict[str, str] = {} # title_key --> paper_id_key we kept

    out: list[Paper] = []

    for p in papers:
        pid = _primary_id(p)
        title_key = normalize_title_key(p.title) if p.title else ""

        # Choose lookup key: prefer id, else title key
        existing: Paper | None = None
        existing_key: str | None = None

        if pid and pid in by_id:
            existing = by_id[pid]
            existing_key = pid
        elif title_key and title_key in by_title:
            existing_key = by_title[title_key]
            existing = by_id.get(existing_key)

        if existing is None:
            # New record
            key = pid or f"title:{title_key}"
            by_id[key] = p
            if title_key:
                by_title[title_key] = key
            out.append(p)
            continue

        # Merge in missing fields from duplicate
        if not existing.abstract and p.abstract:
            existing.abstract = p.abstract
        if not existing.url and p.url:
            existing.url = p.url
        if not existing.year and p.year:
            existing.year = p.year
        if not existing.venue and p.venue:
            existing.venue = p.venue

        # Merge raw metadata (keep existing keys)
        if p.raw:
            for k, v in p.raw.items():
                existing.raw.setdefault(k, v)

    return out
