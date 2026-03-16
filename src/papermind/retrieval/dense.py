"""Dense retrieval baseline with vector indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from papermind.processing.schema import RetrievalResult
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.workspace import _SentenceTransformerBackend
from papermind.retrieval.workspace import _build_faiss_index
from papermind.retrieval.workspace import _document_text
from papermind.retrieval.workspace import _load_faiss
from papermind.retrieval.workspace import _load_sentence_transformer_backend
from papermind.retrieval.workspace import _serializable_payload
from papermind.retrieval.workspace import RetrievalWorkspace


class DenseRetriever(BaseRetriever):
    """Semantic retrieval with sentence-transformers and vector indexing."""

    mode_name = "dense"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        retrieval_config = config.get("retrieval", {})
        dense_config = retrieval_config.get("dense", {})
        self.index_path = Path(dense_config.get("index_path", "data/indices/dense.index"))
        self.metadata_path = Path(dense_config.get("metadata_path", "data/indices/dense_meta.pkl"))
        self.encoder_name = dense_config.get("encoder_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.backend_preference = dense_config.get("backend", "auto")
        self.metric = dense_config.get("metric", "cosine")
        self.batch_size = int(dense_config.get("batch_size", 64))
        self.device = dense_config.get("device", "auto")
        self.local_files_only = bool(dense_config.get("local_files_only", True))

    def build_index(self) -> None:
        self.workspace.build_dense_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        return self.retrieve_batch([query], top_k=top_k)[0]

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[RetrievalResult]]:
        non_empty_queries = [query for query in queries]
        if not non_empty_queries:
            return []
        scores, indices = self.workspace.dense_search_batch(non_empty_queries, top_k=top_k)
        backend = self.workspace.get_dense_backend_name()
        documents = self.workspace.get_documents()
        batched_results: list[list[RetrievalResult]] = []
        for query, row_scores, row_indices in zip(non_empty_queries, scores, indices):
            if not query.strip():
                batched_results.append([])
                continue
            results: list[RetrievalResult] = []
            for score, idx in zip(row_scores, row_indices):
                if int(idx) < 0:
                    continue
                document = documents[int(idx)]
                results.append(
                    RetrievalResult(
                        paper_id=document["paper_id"],
                        score=float(score),
                        metadata={
                            "title": document.get("title", ""),
                            "abstract": document.get("abstract", ""),
                            "year": document.get("year"),
                            "backend": backend,
                        },
                    )
                )
            batched_results.append(results)
        return batched_results


def _search_faiss(query: str, payload: dict[str, Any], index_path: Path, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible helper retained for profiling hooks."""
    backend = _load_sentence_transformer_backend(
        payload["encoder_name"],
        device=payload.get("device", "auto"),
        local_files_only=payload.get("local_files_only", True),
    )
    if backend is None:
        raise RuntimeError("Sentence-transformer backend is unavailable for dense retrieval.")
    faiss_module = _load_faiss()
    if faiss_module is None:
        raise RuntimeError("FAISS backend unavailable for a FAISS dense index.")
    query_embedding = np.asarray(backend.encode([query], show_progress=False), dtype=np.float32)
    index = faiss_module.read_index(str(index_path))
    scores, indices = index.search(query_embedding, top_k)
    return scores[0], indices[0]


def _search_numpy_embeddings(query: str, payload: dict[str, Any], top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible helper retained for profiling hooks."""
    backend = _load_sentence_transformer_backend(
        payload["encoder_name"],
        device=payload.get("device", "auto"),
        local_files_only=payload.get("local_files_only", True),
    )
    if backend is None:
        raise RuntimeError("Sentence-transformer backend is unavailable for dense retrieval.")
    query_embedding = backend.encode([query], show_progress=False)[0]
    embeddings = payload["embeddings"]
    scores = embeddings @ query_embedding
    indices = np.argsort(scores)[::-1][:top_k]
    return scores[indices], indices
