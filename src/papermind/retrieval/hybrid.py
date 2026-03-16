"""Hybrid retrieval via score fusion over dense and sparse baselines."""

from __future__ import annotations

from papermind.processing.schema import RetrievalResult
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.workspace import RetrievalWorkspace


class HybridRetriever(BaseRetriever):
    """Combine dense and BM25 scores with normalized linear fusion."""

    mode_name = "hybrid"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        self.alpha = float(config.get("retrieval", {}).get("hybrid", {}).get("alpha", 0.5))
        self.dense = DenseRetriever(config, workspace=self.workspace)
        self.bm25 = BM25Retriever(config, workspace=self.workspace)

    def build_index(self) -> None:
        self.dense.build_index()
        self.bm25.build_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        return self.retrieve_batch([query], top_k=top_k)[0]

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[RetrievalResult]]:
        dense_results_batch = self.dense.retrieve_batch(queries, top_k=max(top_k * 2, top_k))
        bm25_results_batch = self.bm25.retrieve_batch(queries, top_k=max(top_k * 2, top_k))
        return [
            _fuse_results(dense_results, bm25_results, alpha=self.alpha, top_k=top_k)
            for dense_results, bm25_results in zip(dense_results_batch, bm25_results_batch)
        ]


def _fuse_results(
    dense_results: list[RetrievalResult],
    bm25_results: list[RetrievalResult],
    alpha: float,
    top_k: int,
) -> list[RetrievalResult]:
    dense_scores = _normalize_scores({result.paper_id: result.score for result in dense_results})
    bm25_scores = _normalize_scores({result.paper_id: result.score for result in bm25_results})

    metadata_by_paper: dict[str, dict] = {}
    for result in dense_results + bm25_results:
        metadata_by_paper.setdefault(result.paper_id, {}).update(result.metadata)

    paper_ids = set(dense_scores) | set(bm25_scores)
    fused: list[RetrievalResult] = []
    for paper_id in paper_ids:
        dense_score = dense_scores.get(paper_id, 0.0)
        bm25_score = bm25_scores.get(paper_id, 0.0)
        score = alpha * dense_score + (1.0 - alpha) * bm25_score
        metadata = dict(metadata_by_paper.get(paper_id, {}))
        metadata.update({"dense_score": dense_score, "bm25_score": bm25_score})
        fused.append(RetrievalResult(paper_id=paper_id, score=score, metadata=metadata))

    return sorted(fused, key=lambda item: item.score, reverse=True)[:top_k]


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    min_score = min(values)
    max_score = max(values)
    if max_score <= min_score:
        return {paper_id: 1.0 if score > 0 else 0.0 for paper_id, score in scores.items()}
    return {paper_id: (score - min_score) / (max_score - min_score) for paper_id, score in scores.items()}
