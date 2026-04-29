"""Batch eval: load queries.jsonl; compare embedding rank vs lexical baseline on the same pool."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Project root = parent of eval/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_of_labels_at_k,
)
from src.pipeline import run


def load_queries(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run retrieval eval: embedding rerank vs token-overlap baseline (same pool)"
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=_ROOT / "eval" / "queries.jsonl",
        help="Path to JSONL with keys: query, relevant_ids (list[str])",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        dest="top_k",
        help="Display top-k for pipeline; full pool still used for metrics lists",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        dest="k",
        help="k for Precision@k, HitRate@k, and recall-of-labels@k",
    )
    parser.add_argument(
        "--sleep-between-queries",
        type=float,
        default=4.0,
        help="Seconds to wait after each query (reduces arXiv 429 during batch eval). Set 0 to disable.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        metavar="N",
        help="Only evaluate the first N labeled rows (after filtering). Handy for smoke tests.",
    )
    parser.add_argument(
        "--skip-semantic-scholar",
        action="store_true",
        help="Do not call Semantic Scholar (sets SKIP_SEMANTIC_SCHOLAR=1). Use when labels are arxiv-only or SS is flaky.",
    )
    args = parser.parse_args(argv)

    if args.skip_semantic_scholar:
        os.environ["SKIP_SEMANTIC_SCHOLAR"] = "1"

    rows = load_queries(args.queries)
    if not rows:
        print("No queries loaded.", file=sys.stderr)
        return 1

    # Sums for micro-averages (same weight per query)
    n = 0
    sys_p = sys_mrr = sys_hit = sys_rlab = 0.0
    base_p = base_mrr = base_hit = base_rlab = 0.0

    labeled: list[dict] = []
    for row in rows:
        q = (row.get("query") or "").strip()
        rel = row.get("relevant_ids") or []
        if not q:
            continue
        relevant = {str(x) for x in rel}
        if not relevant:
            continue
        labeled.append(row)

    if args.max_queries is not None:
        labeled = labeled[: max(0, args.max_queries)]

    total = len(labeled)
    for idx, row in enumerate(labeled, start=1):
        q = (row.get("query") or "").strip()
        relevant = {str(x) for x in (row.get("relevant_ids") or [])}

        print(f"eval: query {idx}/{total} … {q[:72]!r}", file=sys.stderr, flush=True)

        _results, _log, ranked_ids, baseline_ids = run(query=q, top_k=args.top_k)
        k = args.k

        sys_p += precision_at_k(ranked_ids, relevant, k=k)
        sys_mrr += mean_reciprocal_rank(ranked_ids, relevant)
        sys_hit += hit_rate_at_k(ranked_ids, relevant, k=k)
        sys_rlab += recall_of_labels_at_k(ranked_ids, relevant, k=k)

        base_p += precision_at_k(baseline_ids, relevant, k=k)
        base_mrr += mean_reciprocal_rank(baseline_ids, relevant)
        base_hit += hit_rate_at_k(baseline_ids, relevant, k=k)
        base_rlab += recall_of_labels_at_k(baseline_ids, relevant, k=k)

        n += 1
        if args.sleep_between_queries > 0:
            time.sleep(args.sleep_between_queries)

    if n == 0:
        print(
            "No labeled queries (relevant_ids non-empty). Add rows to queries.jsonl.",
            file=sys.stderr,
        )
        return 1

    print(f"queries_evaluated={n}")
    print(f"baseline=token_overlap_same_pool  k={args.k}")
    print("")
    print("metric                          system          baseline")
    print("-" * 72)
    kk = args.k
    print(f"P@{kk}_mean (hits/k)             {sys_p / n:.4f}          {base_p / n:.4f}")
    print(f"MRR_mean                        {sys_mrr / n:.4f}          {base_mrr / n:.4f}")
    print(f"HitRate@{kk}_mean (any relevant in top-k) {sys_hit / n:.4f}          {base_hit / n:.4f}")
    print(
        f"RecallOfLabels@{kk}_mean (labels found in top-k) {sys_rlab / n:.4f}          {base_rlab / n:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
