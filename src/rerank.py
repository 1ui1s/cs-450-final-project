"""Embedding-based cosine re-ranking over a candidate pool."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from src import config
from src.schemas import Paper
from src.text_utils import normalize_query, paper_text_for_embedding

# Lazy-load model: first rerank pays model load cost; later calls are fast
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model

def rerank_by_embedding(query: str, papers: list[Paper], top_k: int) -> list[tuple[Paper, float]]:
    """
    Encode query + each paper's title/abstract text, cosine-similarity rank, return top-k.

    Returns (paper, score) sorted descending.
    """
    if not papers:
        return []
    
    top_k = max(1, int(top_k))

    q = normalize_query(query)
    if not q:
        return []

    model = _get_model()

    doc_texts = [paper_text_for_embedding(p.title, p.abstract) for p in papers]

    # normalize_embeddings=True --> vectors are unit length --> cosine sim == dot product
    q_emb = model.encode(
        [q],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )   # shape (1, dimensions)

    d_emb = model.encode(
        doc_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )   # shape (n, dimensions)

    similarities = (d_emb @ q_emb.T).reshape(-1) # shape (n,)

    order = np.argsort(-similarities)
    out: list[tuple[Paper, float]] = []
    for i in order[:top_k]:
        out.append((papers[int(i)], float(similarities[int(i)])))   # (paper, score)
    return out
