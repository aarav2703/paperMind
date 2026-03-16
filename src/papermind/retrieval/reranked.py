"""Explicit reranked retrieval variants."""

from __future__ import annotations

from papermind.processing.schema import RetrievalResult
from papermind.reranking.cross_encoder import CrossEncoderReranker
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.hybrid import HybridRetriever
from papermind.retrieval.workspace import RetrievalWorkspace


class _BaseRerankedRetriever(BaseRetriever):
    """Wrap a base retriever with reranking so it can be benchmarked independently."""

    base_retriever_cls: type[BaseRetriever]
    mode_name = "reranked"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        reranker_config = config.get("retrieval", {}).get("reranker", {})
        self.base_retriever = self.base_retriever_cls(config, workspace=self.workspace)
        self.reranker = CrossEncoderReranker(
            model_name=reranker_config.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            backend=reranker_config.get("backend", "auto"),
            model_path=reranker_config.get("model_path"),
            base_score_weight=float(reranker_config.get("base_score_weight", 0.35)),
        )
        self.initial_k = int(reranker_config.get("initial_k", 20))

    def build_index(self) -> None:
        self.base_retriever.build_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        candidates = self.base_retriever.retrieve(query, top_k=max(top_k, self.initial_k))
        reranked = self.reranker.rerank(query, candidates)
        return reranked[:top_k]


class DenseRerankedRetriever(_BaseRerankedRetriever):
    mode_name = "dense_reranked"
    base_retriever_cls = DenseRetriever


class BM25RerankedRetriever(_BaseRerankedRetriever):
    mode_name = "bm25_reranked"
    base_retriever_cls = BM25Retriever


class HybridRerankedRetriever(_BaseRerankedRetriever):
    mode_name = "hybrid_reranked"
    base_retriever_cls = HybridRetriever
