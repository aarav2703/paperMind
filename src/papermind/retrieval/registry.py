"""Registry for constructing retrieval modes from config."""

from __future__ import annotations

from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.fusion import GraphHybridFusionRetriever
from papermind.retrieval.graph_retrieval import GraphRetriever
from papermind.retrieval.hybrid import HybridRetriever
from papermind.retrieval.reranked import BM25RerankedRetriever, DenseRerankedRetriever, HybridRerankedRetriever
from papermind.retrieval.workspace import RetrievalWorkspace
from papermind.retrieval.workspace import get_retrieval_workspace


RETRIEVER_REGISTRY: dict[str, type[BaseRetriever]] = {
    "dense": DenseRetriever,
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
    "dense_reranked": DenseRerankedRetriever,
    "bm25_reranked": BM25RerankedRetriever,
    "hybrid_reranked": HybridRerankedRetriever,
    "graph": GraphRetriever,
    "graph_hybrid": GraphHybridFusionRetriever,
}


def build_retrievers_from_config(config: dict, workspace: RetrievalWorkspace | None = None) -> dict[str, BaseRetriever]:
    """Instantiate configured retrieval modes."""
    requested_modes = config.get("retrieval", {}).get("modes", [])
    shared_workspace = workspace or get_retrieval_workspace(config)
    retrievers: dict[str, BaseRetriever] = {}
    for mode in requested_modes:
        retriever_cls = RETRIEVER_REGISTRY[mode]
        retrievers[mode] = retriever_cls(config, workspace=shared_workspace)
    return retrievers
