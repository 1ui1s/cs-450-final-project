"""Retrieval metrics for labeled queries."""

from __future__ import annotations


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    P@k: fraction of the top-k positions that are relevant.

    Denominator is always k (standard IR); positions beyond len(ranked_ids) count as misses.
    """
    if k <= 0:
        return 0.0
    hits = 0
    for i in range(k):
        if i < len(ranked_ids) and ranked_ids[i] in relevant_ids:
            hits += 1
    return hits / float(k)


def hit_rate_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    1.0 if any relevant document appears in the top-k positions; else 0.0.

    Intuitive for slides: "success@k" without the P@k multi-label scaling issue.
    """
    if k <= 0 or not relevant_ids:
        return 0.0
    for i in range(min(k, len(ranked_ids))):
        if ranked_ids[i] in relevant_ids:
            return 1.0
    return 0.0


def recall_of_labels_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Fraction of labeled relevant ids that appear anywhere in the top-k slice.

    For a single gold id this equals hit_rate_at_k; for multiple labels it is more informative.
    """
    if not relevant_ids or k <= 0:
        return 0.0
    top = set(ranked_ids[: min(k, len(ranked_ids))])
    found = len(relevant_ids & top)
    return found / float(len(relevant_ids))


def mean_reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    """
    MRR: reciprocal rank of the first relevant document (1-based rank).

    Returns 0.0 if no relevant id appears in ranked_ids.
    """
    if not relevant_ids:
        return 0.0
    for i, doc_id in enumerate(ranked_ids):
        if doc_id in relevant_ids:
            return 1.0 / float(i + 1)
    return 0.0
