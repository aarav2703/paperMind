"""Graph plus hybrid fusion retrieval."""

from __future__ import annotations

from papermind.processing.schema import RetrievalResult
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.graph_retrieval import GraphRetriever
from papermind.retrieval.hybrid import HybridRetriever, _normalize_scores
from papermind.retrieval.workspace import RetrievalWorkspace


class GraphHybridFusionRetriever(BaseRetriever):
    """Fuse graph-derived candidates with dense/sparse hybrid retrieval."""

    mode_name = "graph_hybrid"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        graph_hybrid_config = config.get("retrieval", {}).get("graph_hybrid", {})
        self.graph_weight = float(graph_hybrid_config.get("graph_weight", 0.4))
        self.hybrid_weight = float(graph_hybrid_config.get("hybrid_weight", 0.6))
        self.graph = GraphRetriever(config, workspace=self.workspace)
        self.hybrid = HybridRetriever(config, workspace=self.workspace)

    def build_index(self) -> None:
        self.graph.build_index()
        self.hybrid.build_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        return self.retrieve_batch([query], top_k=top_k)[0]

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[RetrievalResult]]:
        graph_results_batch = self.graph.retrieve_batch(queries, top_k=max(top_k * 2, top_k))
        hybrid_results_batch = self.hybrid.retrieve_batch(queries, top_k=max(top_k * 2, top_k))
        return [
            _fuse_graph_and_hybrid(graph_results, hybrid_results, self.graph_weight, self.hybrid_weight, top_k)
            for graph_results, hybrid_results in zip(graph_results_batch, hybrid_results_batch)
        ]


def _fuse_graph_and_hybrid(
    graph_results: list[RetrievalResult],
    hybrid_results: list[RetrievalResult],
    graph_weight: float,
    hybrid_weight: float,
    top_k: int,
) -> list[RetrievalResult]:
    graph_scores = _normalize_scores({result.paper_id: result.score for result in graph_results})
    hybrid_scores = _normalize_scores({result.paper_id: result.score for result in hybrid_results})
    metadata_by_paper: dict[str, dict] = {}
    for result in graph_results + hybrid_results:
        metadata_by_paper.setdefault(result.paper_id, {}).update(result.metadata)

    results: list[RetrievalResult] = []
    for paper_id in set(graph_scores) | set(hybrid_scores):
        graph_score = graph_scores.get(paper_id, 0.0)
        hybrid_score = hybrid_scores.get(paper_id, 0.0)
        score = graph_weight * graph_score + hybrid_weight * hybrid_score
        metadata = dict(metadata_by_paper.get(paper_id, {}))
        metadata.update({"graph_score": graph_score, "hybrid_score": hybrid_score})
        results.append(RetrievalResult(paper_id=paper_id, score=score, metadata=metadata))

    return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]
