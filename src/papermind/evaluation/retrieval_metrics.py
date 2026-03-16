"""Retrieval metrics used for PaperMind benchmarking."""

from __future__ import annotations

import math


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Compute Recall@k."""
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(relevant_ids & top_k) / len(relevant_ids)


def mrr(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """Compute reciprocal rank."""
    for rank, paper_id in enumerate(retrieved_ids, start=1):
        if paper_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Compute binary nDCG@k."""
    dcg = 0.0
    for rank, paper_id in enumerate(retrieved_ids[:k], start=1):
        if paper_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0
