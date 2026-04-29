# CS 450 Research Assistant — Handoff

For developers joining the project cold: how the pipeline works, how modules compose, and how to run and evaluate it.

## What this project does

Given a natural-language query, the assistant:

1. Builds a **candidate pool** of papers (mostly arXiv, optionally Semantic Scholar).
2. **Dedupes** and merges metadata across sources.
3. **Reranks** by embedding cosine similarity (sentence-transformers).
4. Returns the **top-k** papers with **extractive** summaries (first sentence of abstract, or title).

Eval compares the embedding reranker to a **lexical baseline** (token overlap) on the **same** candidate pool.

---

## Quickstart

```bash
# Install (see requirements.txt; consider pinning versions for reproducibility)
pip install -r requirements.txt

# CLI
python main.py --query "attention is all you need" --top-k 10
python main.py --query "RAG for question answering" --top-k 10 --json
python main.py --query "transformer survey" --top-k 10 --show-log

# Evaluation (embedding vs token baseline)
python eval/run_eval.py --k 5 --top-k 10 --skip-semantic-scholar
```

---

## End-to-end call chain (one query)

| Step | Module | What runs |
|------|--------|-----------|
| 1    | `main.py` | `main()` parses `--query`, `--top-k`, `--json`, `--show-log`. |
| 2    | `src/pipeline.py` | `run(query, top_k)` — thin facade. |
| 3    | `src/agent.py` | `run_agent()` — retrieve loop, then rerank + summarize. |
| 4    | `main.py` | Prints ranked list or JSON. |

**Return tuple from `pipeline.run` / `run_agent`:**

- `results`: `list[RankedPaper]` (top-k for the user).
- `action_log`: strings tracing perceive / decide / act (use `--show-log`).
- `ranked_paper_ids`: full pool ordered by embedding score (for MRR, analysis).
- `baseline_ranked_ids`: same pool ordered by token overlap (eval baseline).

---

## Core modules and functions

### `main.py`

- **`main(argv=None) -> int`**: argparse → `src.pipeline.run()` → print human text or JSON; optional stderr action log.

### `src/pipeline.py`

- **`run(query, top_k)`**: Delegates to `run_agent`. Single entry for CLI, eval, and any future UI.

### `src/agent.py` — orchestration

**`AgentMemory`** (dataclass):

- `papers`: dict keyed by stable id (and merges by id).
- `action_log`: debug / demo trace.
- `subqueries_tried`: avoids repeating the same arXiv subquery.

**`add_papers(new_papers) -> int`**: Inserts/updates `papers` by `paper_id`; returns count of new unique keys added.

**`snapshot() -> list[Paper]`**: Current unique pool as a list.

**`_cscl_rate(papers) -> float`**: Fraction of papers whose `raw["categories"]` contains `cs.CL` (logged only in v1).

**`run_agent(query, top_k)`** — main loop:

1. **`normalize_query`** on the user query (`src.text_utils`).
2. Reads **`src.config`**: `POOL_TARGET`, `MAX_AGENT_STEPS`, `ARXIV_LIMIT`, `SEMANTIC_SCHOLAR_LIMIT`.
3. **Planned arXiv subqueries**: first `cat:cs.CL`, then the normalized user query as a broad fallback.
4. **While** under `MAX_AGENT_STEPS` and below `POOL_TARGET` and still making progress:
   - **Perceive**: pool size, optional cs.CL rate → log.
   - **Stop** if pool target reached, no progress vs last step, or no untried subqueries left.
   - **Act**: `arxiv_client.search(subquery, limit)`.
   - **Step 1 only**: optional `semantic_scholar.search(q, limit)` unless `SKIP_SEMANTIC_SCHOLAR` is set (reduces 429 hammering).
   - **`merge_dedupe`** on `current_pool + arxiv + ss`, then **`add_papers`** into memory.
5. **Finalize**: `merge_dedupe` on full snapshot → **`rerank_by_embedding`** (full pool length) → **`rank_by_token_overlap`** for baseline ids → build **`RankedPaper`** for top-k with **`summarize_paper`**.

### `src/clients/arxiv_client.py`

- **`search(query, limit) -> list[Paper]`**: Normalizes query; uses `arxiv` package with delay, retries, optional `ARXIV_USER_AGENT`; maps to `Paper` with `paper_id="arxiv:<id>"`, `raw` authors/categories. Handles HTTP 429 with exponential backoff (`ARXIV_OUTER_RETRIES`, `ARXIV_BACKOFF_CAP`); may return empty after exhaustion.

Helpers: `_delay_seconds`, `_is_429`, `_arxiv_user_agent`, `_sleep_interruptible`, `_extract_year`.

### `src/clients/semantic_scholar.py`

- **`search(query, limit) -> list[Paper]`**: GET Semantic Scholar graph search; `paper_id="ss:<paperId>"`; retries on 429/5xx; returns empty on total failure so arXiv-only path still works.

### `src/dedupe.py`

- **`merge_dedupe(papers) -> list[Paper]`**: Dedupe by `paper_id` first, else normalized title key. Keeps first occurrence; merges missing `abstract`, `url`, `year`, `venue`, and fills missing `raw` keys from duplicates.

### `src/baseline_rank.py` — lexical baseline

- **`rank_by_token_overlap(query, papers) -> list[str]`**: Tokenize query and each doc (title + abstract) with `[a-z0-9]+`; score = intersection size; sort descending; tie-break by `paper_id`. Returns ordered paper ids (same pool as embedding rerank for fair eval).

### `src/rerank.py` — system ranker

- **`_get_model()`**: Lazy-loads `SentenceTransformer(config.EMBEDDING_MODEL_NAME)`.
- **`rerank_by_embedding(query, papers, top_k) -> list[tuple[Paper, float]]`**: Encodes query and each paper string from `paper_text_for_embedding`; unit-normalized embeddings → cosine = dot product; returns top-k `(Paper, score)` sorted descending.

### `src/summarize_extractive.py`

- **`summarize_paper(paper, max_chars=320) -> str`**: First sentence of abstract (regex split on `.!?`), else title; trim to `max_chars`.

### `src/schemas.py`

- **`Paper`**: `paper_id`, `title`, `abstract`, `year`, `venue`, `url`, `source`, `raw`.
- **`RankedPaper`**: `paper`, `score`, `summary`.

### `src/text_utils.py`

- **`normalize_query`**: Lowercase, strip, collapse whitespace (used for APIs and embeddings).
- **`paper_text_for_embedding`**: Title + abstract as one cleaned string for the encoder.
- **`normalize_title_key`**: Title key for dedupe when ids differ.

### `src/config.py`

- `POOL_TARGET`, `MAX_AGENT_STEPS`, `SEMANTIC_SCHOLAR_LIMIT`, `ARXIV_LIMIT`, `EMBEDDING_MODEL_NAME` (default `sentence-transformers/all-MiniLM-L6-v2`).

---

## Evaluation

### `eval/queries.jsonl`

JSONL rows: `query`, `relevant_ids` (list of expected `paper_id` strings, usually `arxiv:...vN`), optional `notes`.

### `eval/run_eval.py`

- **`load_queries(path)`**: Reads JSONL into dicts.
- **`main()`**: Filters labeled rows; for each query calls `pipeline.run`; accumulates `precision_at_k`, `mean_reciprocal_rank`, `hit_rate_at_k`, `recall_of_labels_at_k` for both `ranked_ids` and `baseline_ids`; optional sleep between queries (`--sleep-between-queries`); `--skip-semantic-scholar` sets `SKIP_SEMANTIC_SCHOLAR=1`.

### `eval/metrics.py`

- **`precision_at_k`**: Hits in top-k / k (k always denominator).
- **`hit_rate_at_k`**: 1 if any relevant in top-k else 0.
- **`recall_of_labels_at_k`**: Fraction of labeled ids found in top-k.
- **`mean_reciprocal_rank`**: 1 / rank of first relevant (1-based); 0 if none.

---

## Practical gotchas

- **arXiv 429**: Polite delays and backoff; batch eval sleeps between queries by default. Tune `ARXIV_DELAY_SECONDS`, `ARXIV_USER_AGENT`.
- **Semantic Scholar**: Only step 1 of the agent; often 429 — optional and skippable via env / eval flag.
- **First embedding run**: May download the sentence-transformers model.
- **Labels must match ids**: arXiv ids include version suffix (`v7`, etc.); if MRR is 0, compare `main.py --json` output ids to `queries.jsonl`.

---

## Dependency summary

See `requirements.txt`: `requests`, `numpy`, `sentence-transformers`, `torch`, `tqdm`, `arxiv`.

---

## Suggested next steps for new owners

- Pin dependency versions for reproducible demos and eval.
- Tune `POOL_TARGET`, subquery strategy, or add pagination for Semantic Scholar if you need more recall.
- Optional Streamlit UI is commented in `requirements.txt` (`pipeline.run` is already the right hook).
