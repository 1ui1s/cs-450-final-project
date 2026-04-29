# AI Research Assistant (CS 450)

Natural-language research assistant: **arXiv-first** retrieval (optional Semantic Scholar on the first agent step), **deduplication**, **embedding rerank** (sentence-transformers), and **extractive** summaries (first sentence of abstract). Includes an **eval** harness that compares embedding rank vs a **token-overlap baseline** on the same candidate pool.

For module-by-module detail and the full call chain, see [HANDOFF.md](HANDOFF.md).

## Setup

From the repository root (the folder that contains `main.py` and `src/`):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

First run may download the embedding model (`sentence-transformers/all-MiniLM-L6-v2` via `src/config.py`).

## Run (CLI)

From the **project root** (directory that contains `main.py` and the `src/` package):

```bash
python main.py --query "attention is all you need" --top-k 10
python main.py --query "RAG for question answering" --top-k 10 --json
python main.py --query "transformer survey" --top-k 10 --show-log
```

- `--json` — machine-readable output.
- `--show-log` — agent perceive/act trace on stderr.

If imports fail (e.g. running from another cwd), use `PYTHONPATH=. python main.py ...` from the project root.

## Evaluation

```bash
python eval/run_eval.py --k 5 --top-k 10 --skip-semantic-scholar
```

Labeled queries live in `eval/queries.jsonl` (`query`, `relevant_ids`). Use `--skip-semantic-scholar` when labels are arXiv-only or to avoid Semantic Scholar rate limits.

## Repository layout

| Path | Role |
|------|------|
| `main.py` | CLI entrypoint |
| `src/pipeline.py` | `run()` — single entry for CLI / eval / UI |
| `src/agent.py` | Retrieval loop, memory, rerank + summarize |
| `src/clients/` | arXiv and Semantic Scholar API clients |
| `src/rerank.py` | Embedding cosine rerank |
| `src/baseline_rank.py` | Lexical baseline (token overlap) |
| `src/dedupe.py` | Merge lists, dedupe by id / title |
| `src/summarize_extractive.py` | Extractive summaries |
| `src/schemas.py`, `src/text_utils.py`, `src/config.py` | Types, text helpers, knobs |
| `eval/` | `queries.jsonl`, `run_eval.py`, `metrics.py` |
| `app_streamlit.py` | Optional UI stub (not wired yet) |
| `HANDOFF.md` | Developer handoff / architecture |

## Environment variables (optional)

| Variable | Purpose |
|----------|---------|
| `SKIP_SEMANTIC_SCHOLAR` | Set to `1` / `true` / `yes` to skip Semantic Scholar (see `src/agent.py`) |
| `ARXIV_DELAY_SECONDS` | Delay between arXiv requests (default `4.0`) |
| `ARXIV_USER_AGENT` | Client identification for arXiv (recommended for production) |
| `ARXIV_OUTER_RETRIES`, `ARXIV_BACKOFF_CAP` | Backoff when arXiv returns HTTP 429 |
| `.env` | Local secrets if you add them later (listed in `.gitignore`) |

Semantic Scholar search uses the public Graph API with **no key** in the current code; respect rate limits in batch eval.

## Requirements

See `requirements.txt` (requests, numpy, sentence-transformers, torch, tqdm, arxiv). Consider pinning versions for reproducible submissions.
