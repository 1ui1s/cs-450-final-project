"""arXiv client using the `arxiv` PyPI package.

We map arXiv results into our unified Paper schema.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import arxiv

from src.schemas import Paper
from src.text_utils import normalize_query


def _delay_seconds() -> float:
    return float(os.environ.get("ARXIV_DELAY_SECONDS", "4.0"))


def _is_429(err: BaseException) -> bool:
    # arxiv.HTTPError uses .status; requests uses .status_code
    for attr in ("status", "status_code"):
        code = getattr(err, attr, None)
        if code == 429:
            return True
    return "429" in str(err)


def _arxiv_user_agent() -> str:
    # https://info.arxiv.org/help/api/user-manual.html — identify the client
    return os.environ.get(
        "ARXIV_USER_AGENT",
        "CS450-ResearchAssistant/1.0 (contact: set ARXIV_USER_AGENT env; +https://arxiv.org/help/api)",
    )


def _sleep_interruptible(seconds: float) -> None:
    """Sleep in small steps so Ctrl+C does not wait the full backoff window."""
    if seconds <= 0:
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(min(1.0, deadline - time.monotonic()))


def _extract_year(published: Any) -> int | None:
    # `published` is typically a datetime.
    try:
        return int(published.year)
    except Exception:
        return None


def search(query: str, limit: int) -> list[Paper]:
    """
    Search arXiv for papers matching `query`.

    Returns a list of Paper records. `paper_id` is stable and prefixed: "arxiv:<id>".
    """
    q = normalize_query(query)
    if not q:
        return []

    limit = max(1, min(int(limit), 200))

    # Polite client: arXiv returns 429 if you burst (common during eval loops).
    client = arxiv.Client(
        page_size=min(limit, 100),
        delay_seconds=_delay_seconds(),
        num_retries=5,
    )
    # Polite identification (may reduce 429 vs anonymous defaults).
    session = getattr(client, "_session", None)
    if session is not None:
        session.headers["User-Agent"] = _arxiv_user_agent()

    # arXiv supports a structured query language, but plain keywords work.
    # We keep it simple for v1.
    search_obj = arxiv.Search(
        query=q,
        max_results=limit,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    max_outer = int(os.environ.get("ARXIV_OUTER_RETRIES", "6"))
    backoff_cap = float(os.environ.get("ARXIV_BACKOFF_CAP", "90.0"))
    last_err: BaseException | None = None

    for outer in range(max_outer):
        papers: list[Paper] = []
        try:
            for result in client.results(search_obj):
                # result.get_short_id() is commonly like "1706.03762v5"
                arxiv_id = getattr(result, "get_short_id", lambda: None)()
                if not arxiv_id:
                    # Fall back to parsing from entry_id URL if needed
                    entry_id = getattr(result, "entry_id", None)
                    arxiv_id = entry_id.rsplit("/", 1)[-1] if isinstance(entry_id, str) else None

                title = (getattr(result, "title", "") or "").strip()
                if not arxiv_id or not title:
                    continue

                abstract = getattr(result, "summary", None)
                abstract = abstract.strip() if isinstance(abstract, str) and abstract.strip() else None

                year = _extract_year(getattr(result, "published", None))

                url = getattr(result, "pdf_url", None) or getattr(result, "entry_id", None)
                url = url.strip() if isinstance(url, str) and url.strip() else None

                # arXiv doesn't always have a "venue"; keep None.
                papers.append(
                    Paper(
                        paper_id=f"arxiv:{arxiv_id}",
                        title=title,
                        abstract=abstract,
                        year=year,
                        venue=None,
                        url=url,
                        source="arxiv",
                        raw={
                            "authors": [a.name for a in getattr(result, "authors", [])],
                            "categories": list(getattr(result, "categories", []) or []),
                        },
                    )
                )

            return papers

        except arxiv.HTTPError as e:
            last_err = e
            if _is_429(e):
                # Exponential backoff; cap so eval does not hang forever.
                sleep_s = min(backoff_cap, 10.0 * (2**outer))
                print(
                    f"arxiv: HTTP 429 for query={q!r} … sleeping {sleep_s:.0f}s "
                    f"(outer retry {outer + 1}/{max_outer}). Set ARXIV_DELAY_SECONDS "
                    f"or pause eval; Ctrl+C aborts.",
                    file=sys.stderr,
                    flush=True,
                )
                _sleep_interruptible(sleep_s)
                continue
            raise

    # Exhausted retries on 429: return empty so agent can still stop gracefully.
    if last_err is not None:
        return []
    return []