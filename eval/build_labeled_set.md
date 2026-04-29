# Labeled evaluation set (~30 queries)

## Fields (`eval/queries.jsonl`)

One JSON object per line, for example:

```json
{"query": "effects of caffeine on sleep quality", "relevant_ids": ["ss:abc123", "arxiv:2301.00001"], "notes": "optional"}
```

Use **stable ids** that your pipeline can emit (e.g. prefixed source + external id) so metrics can match ranked output.

## Protocol

1. Write diverse queries (broad + narrow).
2. For each query, judge a small set of **binary-relevant** document ids (your choice of strictness—document in report).
3. Run `python eval/run_eval.py` after implementing ranking output.
