"""Central configuration: limits, model names, defaults."""

from __future__ import annotations

# TODO: tune for your agent + APIs
POOL_TARGET: int = 100
MAX_AGENT_STEPS: int = 5
SEMANTIC_SCHOLAR_LIMIT: int = 50
ARXIV_LIMIT: int = 50

# sentence-transformers model id
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
