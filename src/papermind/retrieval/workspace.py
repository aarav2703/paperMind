"""Shared retrieval asset workspace for caching heavy resources per process."""

from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from papermind.graph.builder import PaperGraphBuilder
from papermind.processing.schema import PaperRecord
from papermind.utils.jsonl import read_jsonl

_WORKSPACE_LOCK = threading.Lock()
_WORKSPACE_CACHE: dict[tuple[Any, ...], "RetrievalWorkspace"] = {}
WORKSPACE_ARTIFACT_VERSION = 2


def get_retrieval_workspace(config: dict, *, reset: bool = False) -> "RetrievalWorkspace":
    """Return a process-wide shared workspace for a retrieval config."""
    key = _workspace_key(config)
    with _WORKSPACE_LOCK:
        if reset:
            _WORKSPACE_CACHE.pop(key, None)
        workspace = _WORKSPACE_CACHE.get(key)
        if workspace is None:
            workspace = RetrievalWorkspace(config)
            _WORKSPACE_CACHE[key] = workspace
        return workspace


def _workspace_key(config: dict) -> tuple[Any, ...]:
    corpus_config = config.get("corpus", {})
    retrieval_config = config.get("retrieval", {})
    dense_config = retrieval_config.get("dense", {})
    bm25_config = retrieval_config.get("bm25", {})
    graph_config = retrieval_config.get("graph", {})
    return (
        str(corpus_config.get("processed_path", "data/processed/papers.jsonl")),
        str(dense_config.get("index_path", "data/indices/dense.index")),
        str(dense_config.get("metadata_path", "data/indices/dense_meta.pkl")),
        str(dense_config.get("encoder_name", "sentence-transformers/all-MiniLM-L6-v2")),
        str(dense_config.get("backend", "auto")),
        int(dense_config.get("batch_size", 64)),
        str(dense_config.get("device", "auto")),
        bool(dense_config.get("local_files_only", True)),
        str(bm25_config.get("index_path", "data/indices/bm25.pkl")),
        str(graph_config.get("graph_path", "data/graphs/paper_graph.pkl")),
    )


class RetrievalWorkspace:
    """Shared cache for corpus, models, indices, and graph-derived helpers."""

    def __init__(self, config: dict) -> None:
        self.config = config
        corpus_config = config.get("corpus", {})
        retrieval_config = config.get("retrieval", {})
        dense_config = retrieval_config.get("dense", {})
        bm25_config = retrieval_config.get("bm25", {})
        graph_config = retrieval_config.get("graph", {})

        self.corpus_path = Path(corpus_config.get("processed_path", "data/processed/papers.jsonl"))
        self.dense_index_path = Path(dense_config.get("index_path", "data/indices/dense.index"))
        self.dense_metadata_path = Path(dense_config.get("metadata_path", "data/indices/dense_meta.pkl"))
        self.encoder_name = dense_config.get("encoder_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.backend_preference = dense_config.get("backend", "auto")
        self.metric = dense_config.get("metric", "cosine")
        self.batch_size = int(dense_config.get("batch_size", 64))
        self.device = dense_config.get("device", "auto")
        self.local_files_only = bool(dense_config.get("local_files_only", True))
        self.bm25_index_path = Path(bm25_config.get("index_path", "data/indices/bm25.pkl"))
        self.graph_path = Path(graph_config.get("graph_path", "data/graphs/paper_graph.pkl"))
        self.graph_meta_path = self.graph_path.with_suffix(f"{self.graph_path.suffix}.meta.pkl")

        self._documents: list[dict] | None = None
        self._document_lookup: dict[str, dict] | None = None
        self._document_texts: list[str] | None = None
        self._dense_payload: dict[str, Any] | None = None
        self._dense_backend: _SentenceTransformerBackend | None = None
        self._faiss_index: Any | None = None
        self._bm25_payload: dict[str, Any] | None = None
        self._graph: nx.MultiDiGraph | None = None
        self._graph_undirected: nx.Graph | None = None
        self._neighbor_map: dict[str, set[str]] | None = None

    def get_documents(self) -> list[dict]:
        """Load and cache the processed corpus rows once."""
        if self._documents is None:
            self._documents = read_jsonl(self.corpus_path)
        return self._documents

    def get_document_lookup(self) -> dict[str, dict]:
        """Return a paper-id keyed lookup for the processed corpus."""
        if self._document_lookup is None:
            self._document_lookup = {str(row["paper_id"]): row for row in self.get_documents()}
        return self._document_lookup

    def get_document_texts(self) -> list[str]:
        """Return retrieval text for each document in corpus order."""
        if self._document_texts is None:
            self._document_texts = [_document_text(document) for document in self.get_documents()]
        return self._document_texts

    def get_dense_backend(self) -> "_SentenceTransformerBackend | None":
        """Load the embedding model once per process when a dense backend is enabled."""
        if self.backend_preference not in {"auto", "sentence_transformer", "sentence_transformer_faiss"}:
            return None
        if self._dense_backend is None:
            self._dense_backend = _load_sentence_transformer_backend(
                self.encoder_name,
                device=self.device,
                batch_size=self.batch_size,
                local_files_only=self.local_files_only,
            )
        return self._dense_backend

    def get_dense_backend_name(self) -> str:
        """Return the loaded dense backend name."""
        payload = self.get_dense_payload()
        return str(payload["backend"])

    def build_dense_index(self) -> None:
        """Build dense artifacts once, otherwise load them from disk."""
        if self.dense_metadata_path.exists() and self._dense_artifact_matches():
            self.get_dense_payload()
            return

        documents = self.get_documents()
        if not documents:
            raise ValueError(f"No processed documents found at {self.corpus_path}")

        texts = self.get_document_texts()
        sentence_backend = self.get_dense_backend()
        payload: dict[str, Any]

        if sentence_backend is not None:
            print(f"[PaperMind] Dense encoding with {self.encoder_name} on device={sentence_backend.device} batch_size={self.batch_size}")
            embeddings = sentence_backend.encode(texts, show_progress=True)
            faiss_module = _load_faiss()
            if faiss_module is not None:
                index = _build_faiss_index(faiss_module, embeddings)
                self.dense_index_path.parent.mkdir(parents=True, exist_ok=True)
                faiss_module.write_index(index, str(self.dense_index_path))
                self._faiss_index = index
                payload = {
                    "backend": "sentence_transformer_faiss",
                    "encoder_name": self.encoder_name,
                    "dimension": int(embeddings.shape[1]),
                    "device": sentence_backend.device,
                    "local_files_only": self.local_files_only,
                }
            else:
                self.dense_index_path.parent.mkdir(parents=True, exist_ok=True)
                with self.dense_index_path.open("wb") as handle:
                    pickle.dump({"embeddings": embeddings}, handle)
                payload = {
                    "backend": "sentence_transformer_numpy",
                    "encoder_name": self.encoder_name,
                    "dimension": int(embeddings.shape[1]),
                    "embeddings": embeddings,
                    "device": sentence_backend.device,
                    "local_files_only": self.local_files_only,
                }
        else:
            vectorizer = TfidfVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform(texts)
            self.dense_index_path.parent.mkdir(parents=True, exist_ok=True)
            with self.dense_index_path.open("wb") as handle:
                pickle.dump({"vectorizer": vectorizer, "matrix": matrix}, handle)
            payload = {
                "backend": "tfidf_fallback",
                "vectorizer": vectorizer,
                "matrix": matrix,
            }

        self._dense_payload = payload
        with self.dense_metadata_path.open("wb") as handle:
            pickle.dump(
                {
                    "documents": documents,
                    "payload": _serializable_payload(payload),
                    "corpus_path": str(self.corpus_path),
                    "document_count": len(documents),
                    "artifact_version": WORKSPACE_ARTIFACT_VERSION,
                },
                handle,
            )

    def get_dense_payload(self) -> dict[str, Any]:
        """Load dense index metadata and in-memory search structures once."""
        if self._dense_payload is not None:
            return self._dense_payload
        if not self.dense_metadata_path.exists():
            self.build_dense_index()
            return self._dense_payload or {}
        with self.dense_metadata_path.open("rb") as handle:
            metadata = pickle.load(handle)
        if not self._artifact_matches_current_corpus(metadata):
            self.build_dense_index()
            return self._dense_payload or {}
        payload = metadata["payload"]
        backend = payload["backend"]
        if backend == "sentence_transformer_faiss":
            faiss_module = _load_faiss()
            if faiss_module is None:
                raise RuntimeError("FAISS backend unavailable for a FAISS dense index.")
            self._faiss_index = faiss_module.read_index(str(self.dense_index_path))
        elif backend == "sentence_transformer_numpy":
            with self.dense_index_path.open("rb") as handle:
                stored = pickle.load(handle)
            payload["embeddings"] = stored["embeddings"]
        elif backend == "tfidf_fallback":
            with self.dense_index_path.open("rb") as handle:
                stored = pickle.load(handle)
            payload["vectorizer"] = stored["vectorizer"]
            payload["matrix"] = stored["matrix"]
        self._dense_payload = payload
        return payload

    def dense_search(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search the dense index for one query."""
        scores, indices = self.dense_search_batch([query], top_k=top_k)
        return scores[0], indices[0]

    def dense_search_batch(self, queries: list[str], top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search the dense index for one or more queries without reloading assets."""
        payload = self.get_dense_payload()
        if not queries:
            return np.empty((0, top_k), dtype=np.float32), np.empty((0, top_k), dtype=np.int64)

        backend = payload["backend"]
        if backend == "sentence_transformer_faiss":
            sentence_backend = self.get_dense_backend()
            if sentence_backend is None or self._faiss_index is None:
                raise RuntimeError("Sentence-transformer or FAISS backend unavailable for dense retrieval.")
            query_embeddings = np.asarray(sentence_backend.encode(queries, show_progress=False), dtype=np.float32)
            scores, indices = self._faiss_index.search(query_embeddings, top_k)
            return scores, indices
        if backend == "sentence_transformer_numpy":
            sentence_backend = self.get_dense_backend()
            if sentence_backend is None:
                raise RuntimeError("Sentence-transformer backend unavailable for dense retrieval.")
            query_embeddings = np.asarray(sentence_backend.encode(queries, show_progress=False), dtype=np.float32)
            embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
            score_matrix = query_embeddings @ embeddings.T
            return _top_k_from_score_matrix(score_matrix, top_k)

        vectorizer: TfidfVectorizer = payload["vectorizer"]
        matrix = payload["matrix"]
        query_matrix = vectorizer.transform(queries)
        score_matrix = (query_matrix @ matrix.T).toarray()
        return _top_k_from_score_matrix(score_matrix, top_k)

    def build_bm25_index(self) -> None:
        """Build BM25 artifacts once, otherwise load them from disk."""
        if self.bm25_index_path.exists() and self._bm25_artifact_matches():
            self.get_bm25_payload()
            return

        documents = self.get_documents()
        if not documents:
            raise ValueError(f"No processed documents found at {self.corpus_path}")

        doc_tokens = [_document_tokens(document) for document in documents]
        doc_freqs = [_term_frequencies(tokens) for tokens in doc_tokens]
        avg_doc_len = sum(len(tokens) for tokens in doc_tokens) / max(len(doc_tokens), 1)
        payload = {
            "doc_tokens": doc_tokens,
            "doc_freqs": doc_freqs,
            "idf": _inverse_document_frequency(doc_tokens),
            "avg_doc_len": avg_doc_len,
            "corpus_path": str(self.corpus_path),
            "document_count": len(documents),
            "artifact_version": WORKSPACE_ARTIFACT_VERSION,
        }
        self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.bm25_index_path.open("wb") as handle:
            pickle.dump(payload, handle)
        self._bm25_payload = payload

    def get_bm25_payload(self) -> dict[str, Any]:
        """Load BM25 payload once."""
        if self._bm25_payload is not None:
            return self._bm25_payload
        if not self.bm25_index_path.exists():
            self.build_bm25_index()
            return self._bm25_payload or {}
        with self.bm25_index_path.open("rb") as handle:
            self._bm25_payload = pickle.load(handle)
        if not self._artifact_matches_current_corpus(self._bm25_payload):
            self._bm25_payload = None
            self.build_bm25_index()
            return self._bm25_payload or {}
        return self._bm25_payload

    def bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return top-k BM25 matches as corpus indices and scores."""
        payload = self.get_bm25_payload()
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scored_results: list[tuple[int, float]] = []
        for index, (tokens, term_freqs) in enumerate(zip(payload["doc_tokens"], payload["doc_freqs"])):
            score = _bm25_score(
                query_tokens=query_tokens,
                doc_tokens=tokens,
                term_freqs=term_freqs,
                idf=payload["idf"],
                avg_doc_len=payload["avg_doc_len"],
            )
            scored_results.append((index, score))
        ranked = sorted(scored_results, key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def build_graph_index(self) -> None:
        """Build graph artifacts once, otherwise load them from disk."""
        if self.graph_path.exists() and self.graph_meta_path.exists() and self._graph_artifact_matches():
            self.get_graph()
            return
        records = [PaperRecord.from_dict(row) for row in self.get_documents()]
        graph = PaperGraphBuilder().build(records)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        with self.graph_path.open("wb") as handle:
            pickle.dump(graph, handle)
        with self.graph_meta_path.open("wb") as handle:
            pickle.dump(
                {
                    "corpus_path": str(self.corpus_path),
                    "document_count": len(records),
                    "artifact_version": WORKSPACE_ARTIFACT_VERSION,
                },
                handle,
            )
        self._graph = graph
        self._graph_undirected = graph.to_undirected(as_view=True)
        self._neighbor_map = _build_neighbor_map(graph)

    def get_graph(self) -> nx.MultiDiGraph:
        """Load the graph once."""
        if self._graph is not None:
            return self._graph
        if not self.graph_path.exists():
            self.build_graph_index()
            return self._graph or nx.MultiDiGraph()
        if self.graph_meta_path.exists():
            with self.graph_meta_path.open("rb") as handle:
                metadata = pickle.load(handle)
            if not self._artifact_matches_current_corpus(metadata):
                self.build_graph_index()
                return self._graph or nx.MultiDiGraph()
        else:
            self.build_graph_index()
            return self._graph or nx.MultiDiGraph()
        with self.graph_path.open("rb") as handle:
            self._graph = pickle.load(handle)
        self._graph_undirected = self._graph.to_undirected(as_view=True)
        self._neighbor_map = _build_neighbor_map(self._graph)
        return self._graph

    def get_undirected_graph(self) -> nx.Graph:
        """Return a cached undirected graph view."""
        if self._graph_undirected is None:
            self.get_graph()
        return self._graph_undirected or nx.Graph()

    def get_neighbor_map(self) -> dict[str, set[str]]:
        """Return cached neighbor sets for graph scoring."""
        if self._neighbor_map is None:
            self.get_graph()
        return self._neighbor_map or {}

    def _artifact_matches_current_corpus(self, metadata: dict[str, Any]) -> bool:
        return (
            metadata.get("corpus_path") == str(self.corpus_path)
            and int(metadata.get("document_count", -1)) == len(self.get_documents())
            and int(metadata.get("artifact_version", -1)) == WORKSPACE_ARTIFACT_VERSION
        )

    def _dense_artifact_matches(self) -> bool:
        with self.dense_metadata_path.open("rb") as handle:
            metadata = pickle.load(handle)
        return self._artifact_matches_current_corpus(metadata)

    def _bm25_artifact_matches(self) -> bool:
        with self.bm25_index_path.open("rb") as handle:
            payload = pickle.load(handle)
        return self._artifact_matches_current_corpus(payload)

    def _graph_artifact_matches(self) -> bool:
        with self.graph_meta_path.open("rb") as handle:
            metadata = pickle.load(handle)
        return self._artifact_matches_current_corpus(metadata)


def _document_text(document: dict) -> str:
    title = document.get("title", "")
    abstract = document.get("abstract", "")
    authors = " ".join(document.get("authors", []))
    categories = " ".join(document.get("categories", []))
    primary_category = document.get("primary_category", "")
    return f"{title} {abstract} {authors} {categories} {primary_category}".strip()


def _document_tokens(document: dict) -> list[str]:
    abstract = document.get("abstract", "")
    title = document.get("title", "")
    authors = " ".join(document.get("authors", []))
    categories = " ".join(document.get("categories", []))
    primary_category = document.get("primary_category", "")
    return _tokenize(f"{title} {abstract} {authors} {categories} {primary_category}")


def _build_faiss_index(faiss_module: Any, embeddings: np.ndarray) -> Any:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    dimension = embeddings.shape[1]
    index = faiss_module.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def _build_neighbor_map(graph: nx.MultiDiGraph) -> dict[str, set[str]]:
    neighbor_map: dict[str, set[str]] = {}
    for node_id in graph.nodes:
        neighbor_map[str(node_id)] = set(graph.neighbors(node_id)) | set(graph.predecessors(node_id))
    return neighbor_map


def _top_k_from_score_matrix(score_matrix: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    if score_matrix.size == 0:
        return np.empty((score_matrix.shape[0], 0), dtype=np.float32), np.empty((score_matrix.shape[0], 0), dtype=np.int64)
    indices = np.argsort(score_matrix, axis=1)[:, ::-1][:, :top_k]
    scores = np.take_along_axis(score_matrix, indices, axis=1)
    return scores.astype(np.float32, copy=False), indices.astype(np.int64, copy=False)


def _serializable_payload(payload: dict[str, Any]) -> dict[str, Any]:
    serializable = dict(payload)
    if serializable.get("backend") in {"sentence_transformer_numpy", "tfidf_fallback"}:
        serializable.pop("embeddings", None)
        serializable.pop("vectorizer", None)
        serializable.pop("matrix", None)
    return serializable


def _load_faiss() -> Any | None:
    try:
        import faiss  # type: ignore
    except Exception:
        return None
    return faiss


def _load_sentence_transformer_backend(
    encoder_name: str,
    device: str = "auto",
    batch_size: int = 64,
    local_files_only: bool = True,
) -> "_SentenceTransformerBackend | None":
    try:
        return _SentenceTransformerBackend(
            encoder_name,
            device=device,
            batch_size=batch_size,
            local_files_only=local_files_only,
        )
    except Exception:
        return None


class _SentenceTransformerBackend:
    """Small wrapper around sentence-transformers to keep imports local."""

    def __init__(
        self,
        encoder_name: str,
        device: str = "auto",
        batch_size: int = 64,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = resolved_device
        self.batch_size = batch_size
        self.model = SentenceTransformer(encoder_name, device=resolved_device, local_files_only=local_files_only)

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        embeddings = []
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Dense embedding batches")
        for start in iterator:
            batch = texts[start : start + self.batch_size]
            batch_embeddings = self.model.encode(
                batch,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings.append(np.asarray(batch_embeddings, dtype=np.float32))
        return np.vstack(embeddings) if embeddings else np.empty((0, 0), dtype=np.float32)


def _tokenize(text: str) -> list[str]:
    import re

    token_pattern = re.compile(r"\b\w+\b")
    return [token.lower() for token in token_pattern.findall(text)]


def _term_frequencies(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _inverse_document_frequency(documents: list[list[str]]) -> dict[str, float]:
    import math

    document_count = len(documents)
    document_frequency: dict[str, int] = {}
    for tokens in documents:
        for token in set(tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    return {
        token: math.log(1 + (document_count - freq + 0.5) / (freq + 0.5))
        for token, freq in document_frequency.items()
    }


def _bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    term_freqs: dict[str, int],
    idf: dict[str, float],
    avg_doc_len: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    score = 0.0
    doc_len = len(doc_tokens)
    for token in query_tokens:
        if token not in term_freqs:
            continue
        term_frequency = term_freqs[token]
        numerator = term_frequency * (k1 + 1)
        denominator = term_frequency + k1 * (1 - b + b * (doc_len / max(avg_doc_len, 1.0)))
        score += idf.get(token, 0.0) * (numerator / denominator)
    return score
