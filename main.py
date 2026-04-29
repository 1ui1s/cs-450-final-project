"""CLI entrypoint: parse args, run pipeline, print results."""

from __future__ import annotations

import argparse
import json
import sys

from src.pipeline import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI Research Assistant (CS450)")
    parser.add_argument("--query", type=str, required=True, help="Natural language topic query")
    parser.add_argument("--top-k", type=int, default=10, dest="top_k", help="Number of final results")
    parser.add_argument("--show-log", action="store_true", help="Print agent action log to stderr")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text")

    args = parser.parse_args(argv)

    results, action_log, _ranked_ids, _baseline_ids = run(
        query=args.query, top_k=args.top_k
    )

    if args.show_log:
        for line in action_log:
            print(line, file=sys.stderr)

    if args.json:
        payload = [
            {
                "paper_id": r.paper.paper_id,
                "title": r.paper.title,
                "url": r.paper.url,
                "year": r.paper.year,
                "source": r.paper.source,
                "score": r.score,
                "summary": r.summary,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for i, r in enumerate(results, start=1):
            print(f"{i}. {r.paper.title}")
            print(f"   id: {r.paper.paper_id} | source: {r.paper.source} | score: {r.score:.3f}")
            if r.paper.url:
                print(f"   link: {r.paper.url}")
            print(f"   summary: {r.summary}")
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())