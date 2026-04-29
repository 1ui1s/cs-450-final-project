"""
Tool-using agent: perceive -> decide -> act with memory and stop conditions.

Agent behaviors (v1):
  - Candidate generation is arXiv-first (efficient, keyless).
  - Local dedupe + embedding rerank provides semantic relevance.
  - Summaries are extractive (first sentence) for faithfulness.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src import config
from src.baseline_rank import rank_by_token_overlap
from src.clients import arxiv_client
from src.clients import semantic_scholar
from src.dedupe import merge_dedupe
from src.rerank import rerank_by_embedding
from src.schemas import Paper, RankedPaper
from src.summarize_extractive import summarize_paper
from src.text_utils import normalize_query


@dataclass
class AgentMemory:
    papers: dict[str, Paper] = field(default_factory=dict)
    action_log: list[str] = field(default_factory=list)
    subqueries_tried: list[str] = field(default_factory=list)

    def add_papers(self, new_papers: list[Paper]) -> int:
        before = len(self.papers)
        for p in new_papers:
            self.papers[p.paper_id] = p
        return len(self.papers) - before

    def snapshot(self) -> list[Paper]:
        return list(self.papers.values())


def _cscl_rate(papers: list[Paper]) -> float:
    # arXiv papers have categories in raw["categories"]
    if not papers:
        return 0.0
    hits = 0
    for p in papers:
        cats = p.raw.get("categories")
        if isinstance(cats, list) and "cs.CL" in cats:
            hits += 1
    return hits / max(1, len(papers))


def run_agent(query: str, top_k: int) -> tuple[list[RankedPaper], list[str], list[str], list[str]]:
    """
    Run the autonomous retrieval + rerank + summarize loop.

    Returns:
        ranked_results: final list for the user (length up to top_k)
        action_log: human-readable trace for debugging / Streamlit / report
        ranked_paper_ids: full pool ordered by embedding score (for eval MRR)
        baseline_ranked_ids: same pool ordered by lexical token overlap (single baseline)
    """
    q = normalize_query(query)
    mem = AgentMemory()
    if not q:
        return ([], ["empty_query"], [], [])

    top_k = max(1, int(top_k))

    # Agent knobs (use config defaults; keep v1 simple)
    pool_target = config.POOL_TARGET
    max_steps = config.MAX_AGENT_STEPS
    arxiv_limit = config.ARXIV_LIMIT
    ss_limit = config.SEMANTIC_SCHOLAR_LIMIT

    # Step plan: try in-domain arXiv pool first, then broaden.
    # Strategy 1: robust NLP restriction = cat:cs.CL only (high recall), then rerank locally.
    arxiv_queries = [
        "cat:cs.CL",
        q,  # broad fallback if needed
    ]

    step = 0
    last_unique = 0

    while step < max_steps:
        step += 1
        mem.action_log.append(f"step={step}")

        # Perceive
        current_pool = mem.snapshot()
        unique = len(current_pool)
        cscl = _cscl_rate(current_pool)
        mem.action_log.append(f"perceive_unique={unique}")
        mem.action_log.append(f"perceive_csCL_rate={cscl:.2f}")

        # Stop rules
        if unique >= pool_target:
            mem.action_log.append("stop=pool_target_reached")
            break
        if unique == last_unique and step > 1:
            mem.action_log.append("stop=no_progress")
            break

        last_unique = unique

        # Decide next action: pick next untried arXiv query
        next_q = None
        for candidate in arxiv_queries:
            if candidate not in mem.subqueries_tried:
                next_q = candidate
                break

        # If we've tried planned queries, just stop and rerank what we have.
        if next_q is None:
            mem.action_log.append("stop=no_more_queries")
            break

        mem.subqueries_tried.append(next_q)

        # Act: arXiv search
        mem.action_log.append(f"act=arxiv_search query={next_q!r} limit={arxiv_limit}")
        arxiv_papers = arxiv_client.search(next_q, arxiv_limit)
        mem.action_log.append(f"observe=arxiv_returned n={len(arxiv_papers)}")

        # Best-effort: Semantic Scholar (may be 429; OK if empty)
        # We only try once (first step) to avoid repeated 429 hammering.
        ss_papers: list[Paper] = []
        skip_ss = os.environ.get("SKIP_SEMANTIC_SCHOLAR", "").lower() in ("1", "true", "yes")
        if step == 1 and not skip_ss:
            mem.action_log.append(f"act=semantic_scholar_search query={q!r} limit={ss_limit}")
            ss_papers = semantic_scholar.search(q, ss_limit)
            mem.action_log.append(f"observe=semantic_scholar_returned n={len(ss_papers)}")
        elif step == 1 and skip_ss:
            mem.action_log.append("act=semantic_scholar_search skipped (SKIP_SEMANTIC_SCHOLAR=1)")

        # Merge + dedupe + remember
        merged = merge_dedupe(current_pool + arxiv_papers + ss_papers)
        delta = mem.add_papers(merged)  # adds/updates by paper_id keys
        mem.action_log.append(f"memory_unique_delta={delta}")

    # Finalize: rerank + summarize
    pool = merge_dedupe(mem.snapshot())
    mem.action_log.append(f"final_pool_unique={len(pool)}")

    ranked_full = rerank_by_embedding(q, pool, top_k=len(pool))
    ranked_paper_ids = [paper.paper_id for paper, _ in ranked_full]
    baseline_ranked_ids = rank_by_token_overlap(q, pool)

    results: list[RankedPaper] = []
    for paper, score in ranked_full[:top_k]:
        results.append(
            RankedPaper(
                paper=paper,
                score=score,
                summary=summarize_paper(paper),
            )
        )

    return (results, mem.action_log, ranked_paper_ids, baseline_ranked_ids)