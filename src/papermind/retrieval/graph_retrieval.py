"""Graph-aware retrieval utilities for PaperMind."""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx

from papermind.graph.traversal import multi_hop_paper_distances
from papermind.processing.schema import RetrievalResult
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.workspace import RetrievalWorkspace


class GraphRetriever(BaseRetriever):
    """Retrieve papers via graph expansion from query-seeded papers."""

    mode_name = "graph"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        graph_config = config.get("retrieval", {}).get("graph", {})
        self.graph_path = Path(graph_config.get("graph_path", "data/graphs/paper_graph.pkl"))
        self.traversal_depth = int(graph_config.get("traversal_depth", 2))
        self.seed_k = int(graph_config.get("seed_k", 3))
        self.seed_retriever = BM25Retriever(config, workspace=self.workspace)

    def build_index(self) -> None:
        self.seed_retriever.build_index()
        self.workspace.build_graph_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        graph = self.workspace.get_graph()
        seed_results = self.seed_retriever.retrieve(query, top_k=self.seed_k)
        if not seed_results:
            return []

        seed_score_lookup = {result.paper_id: result.score for result in seed_results}
        seed_ids = [result.paper_id for result in seed_results]
        distances = multi_hop_paper_distances(
            graph,
            seed_ids,
            depth=self.traversal_depth,
            undirected_graph=self.workspace.get_undirected_graph(),
        )
        paper_lookup = self.workspace.get_document_lookup()
        neighbor_map = self.workspace.get_neighbor_map()

        results: list[RetrievalResult] = []
        for paper_id, seed_score in seed_score_lookup.items():
            document = paper_lookup.get(paper_id, {})
            results.append(
                RetrievalResult(
                    paper_id=paper_id,
                    score=float(seed_score) + 1.0,
                    metadata=_graph_metadata(document, hop_distance=0, seed_score=seed_score),
                )
            )

        for paper_id, distance in distances.items():
            if paper_id in seed_score_lookup:
                continue
            document = paper_lookup.get(paper_id, {})
            neighbor_bonus = _shared_structure_bonus(graph, seed_ids, paper_id, neighbor_map=neighbor_map)
            score = (1.0 / (distance + 1.0)) + neighbor_bonus
            results.append(
                RetrievalResult(
                    paper_id=paper_id,
                    score=float(score),
                    metadata=_graph_metadata(document, hop_distance=distance, seed_score=0.0, neighbor_bonus=neighbor_bonus),
                )
            )

        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]


def _graph_metadata(document: dict, hop_distance: int, seed_score: float, neighbor_bonus: float = 0.0) -> dict:
    return {
        "title": document.get("title", ""),
        "abstract": document.get("abstract", ""),
        "year": document.get("year"),
        "hop_distance": hop_distance,
        "seed_score": seed_score,
        "neighbor_bonus": neighbor_bonus,
    }


def _shared_structure_bonus(
    graph: nx.MultiDiGraph | None,
    seed_ids: list[str],
    paper_id: str,
    neighbor_map: dict[str, set[str]] | None = None,
) -> float:
    if graph is None or paper_id not in graph:
        return 0.0
    cached_neighbors = neighbor_map or {}
    neighbors = cached_neighbors.get(str(paper_id))
    if neighbors is None:
        neighbors = set(graph.neighbors(paper_id)) | set(graph.predecessors(paper_id))
    score = 0.0
    for seed_id in seed_ids:
        if seed_id not in graph:
            continue
        seed_neighbors = cached_neighbors.get(str(seed_id))
        if seed_neighbors is None:
            seed_neighbors = set(graph.neighbors(seed_id)) | set(graph.predecessors(seed_id))
        shared = neighbors & seed_neighbors
        if not shared:
            continue
        score += min(0.5, 0.05 * len(shared))
    return score
