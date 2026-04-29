"""
Semantic Scholar API client.

We use Semantic Scholar's Graph API to search papers and retrieve metadata + abstracts.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from src.schemas import Paper
from src.text_utils import normalize_query

_SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


def _to_int(x: Any) -> int | None:
    try:
        if x is None:
            return None
        return int(x)
    except (TypeError, ValueError):
        return None

def search(query: str, limit: int) -> list[Paper]:
    """
    Search Semantic Scholar for papers matching 'query'.

    Returns a list of Paper records. 'paper_id' is stable and prefixed: "ss:<paperId>".
    """
    q = normalize_query(query)
    if not q:
        return []
    
    # Keep v1 simple: one request with bounded limit.
    # If we want more recall, we'll add pagination with 'offset'.
    limit = max(1, min(int(limit), 100))

    params = {
        "query": q,
        "limit": limit,
        # Ask for just what we need (more fiels --> bigger payloads)
        "fields": "paperId,title,abstract,year,venue,url,externalIds",
    }

    # Basic retry for rate limiting/errors
    for attempt in range (3):
        resp = requests.get(_SEMANTIC_SCHOLAR_SEARCH_URL, params=params, timeout=30)

        # Too many requests
        if resp.status_code == 429:
            # Respect Retry-After when provided.
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                time.sleep(float(retry_after))
            else:
                time.sleep(5.0 * (1.0 + attempt))
            continue

        if 500 <= resp.status_code < 600:
            # Server error
            time.sleep(1.0 + attempt)
            continue

        resp.raise_for_status()
        payload = resp.json()
        break
    else:
        # If all retries fail, return empty; caller can still proceed with arXiv
        return []

    data = payload.get("data", []) or []
    papers: list[Paper] = []

    for item in data:
        if not isinstance(item, dict):
            continue
        
        paper_id_raw = item.get("paperId")
        title = (item.get("title") or "").strip()
        if not paper_id_raw or not title:
            continue

        abstract = item.get("abstract")
        abstract = abstract.strip() if isinstance(abstract, str) and abstract.strip() else None

        year = _to_int(item.get("year"))
        venue = item.get("venue")
        venue = venue.strip() if isinstance(venue, str) and venue.strip() else None

        url = item.get("url")
        url = url.strip() if isinstance(url, str) and url.strip() else None

        external_ids = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}

        papers.append(
            Paper(
                paper_id=f"ss:{paper_id_raw}",
                title=title,
                abstract=abstract,
                year=year,
                venue=venue,
                url=url,
                source="semantic_scholar",
                raw={"external_ids": external_ids},
            )
        )

    return papers
