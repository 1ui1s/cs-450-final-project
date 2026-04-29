"""Single entry used by CLI, eval, and optional Streamlit."""

from __future__ import annotations

from src.agent import run_agent
from src.schemas import RankedPaper


def run(
    query: str, top_k: int = 10
) -> tuple[list[RankedPaper], list[str], list[str], list[str]]:
    """
    Run the assistant end-to-end.

    Returns:
        results: ranked papers with scores + summaries (length up to top_k)
        action_log: the agent trace (perceive/decide/act evidence)
        ranked_paper_ids: full candidate pool ordered by embedding (for MRR / analysis)
        baseline_ranked_ids: same pool ordered by token-overlap (lexical baseline for eval)
    """
    results, action_log, ranked_paper_ids, baseline_ranked_ids = run_agent(
        query=query, top_k=top_k
    )
    return results, action_log, ranked_paper_ids, baseline_ranked_ids
