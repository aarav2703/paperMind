"""Cross-encoder reranking abstractions."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from papermind.processing.schema import RetrievalResult


class CrossEncoderReranker:
    """Rerank retrieval candidates using a query-document scoring model."""

    def __init__(
        self,
        model_name: str,
        backend: str = "auto",
        model_path: str | None = None,
        base_score_weight: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.model_path = model_path
        self.base_score_weight = float(base_score_weight)
        self._model = None

    def rerank(self, query: str, candidates: list[RetrievalResult]) -> list[RetrievalResult]:
        """Return reranked candidates.

        Uses a real cross-encoder when available and otherwise falls back to a
        lightweight lexical overlap scorer so the benchmark loop remains runnable.
        """
        if not candidates:
            return []

        documents = [_candidate_text(candidate) for candidate in candidates]
        scores = self.score_pairs(query, documents)

        final_scores = [float(score) for score in scores]
        if self.base_score_weight > 0.0:
            reranker_scores = _normalize(scores)
            base_scores = _normalize([candidate.score for candidate in candidates])
            final_scores = [
                ((1.0 - self.base_score_weight) * reranker_score) + (self.base_score_weight * base_score)
                for reranker_score, base_score in zip(reranker_scores, base_scores)
            ]

        reranked: list[RetrievalResult] = []
        for candidate, raw_score, final_score in zip(candidates, scores, final_scores):
            metadata = dict(candidate.metadata)
            metadata["base_score"] = float(candidate.score)
            metadata["raw_reranker_score"] = float(raw_score)
            metadata["reranker_score"] = float(final_score)
            reranked.append(RetrievalResult(paper_id=candidate.paper_id, score=float(final_score), metadata=metadata))

        return sorted(reranked, key=lambda item: item.score, reverse=True)

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Score query-document pairs with the configured backend."""
        model = self._load_model()
        if model is not None:
            pairs = [(query, document) for document in documents]
            scores = model.predict(pairs)
            return [float(score) for score in np.asarray(scores).ravel()]
        return [_lexical_overlap_score(query, document) for document in documents]

    def _load_model(self) -> Any | None:
        if self.backend == "trained_local":
            if self._model is not None:
                return self._model
            if not self.model_path:
                return None
            path = Path(self.model_path)
            if not path.exists():
                return None
            with path.open("rb") as handle:
                self._model = pickle.load(handle)
            return self._model
        if self.backend == "lexical_overlap":
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            model_source = self.model_name
            if self.model_path and Path(self.model_path).exists():
                model_source = self.model_path
            self._model = CrossEncoder(model_source)
            return self._model
        except Exception:
            return None

        return None


class LocalPairwiseReranker:
    """Simple local reranker model based on TF-IDF + logistic regression."""

    def __init__(self, vectorizer: Any, classifier: Any) -> None:
        self.vectorizer = vectorizer
        self.classifier = classifier

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        texts = [_pair_text(query, document) for query, document in pairs]
        features = self.vectorizer.transform(texts)
        if hasattr(self.classifier, "predict_proba"):
            return self.classifier.predict_proba(features)[:, 1]
        return self.classifier.decision_function(features)


def _candidate_text(candidate: RetrievalResult) -> str:
    title = str(candidate.metadata.get("title", ""))
    abstract = str(candidate.metadata.get("abstract", ""))
    return f"{title} {abstract}".strip()


def _lexical_overlap_score(query: str, document: str) -> float:
    query_terms = set(query.lower().split())
    document_terms = set(document.lower().split())
    if not query_terms or not document_terms:
        return 0.0
    overlap = len(query_terms & document_terms)
    return overlap / len(query_terms)


def _pair_text(query: str, document: str) -> str:
    return f"{query} [SEP] {document}".strip()


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    minimum = min(values)
    maximum = max(values)
    if maximum <= minimum:
        return [1.0 if value > 0 else 0.0 for value in values]
    return [(value - minimum) / (maximum - minimum) for value in values]
