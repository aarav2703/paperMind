"""Generation-side metrics for grounded scientific answers."""

from __future__ import annotations

import re


TOKEN_PATTERN = re.compile(r"\b\w+\b")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "for",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def citation_grounding_precision(predicted_citations: list[str], supported_citations: set[str]) -> float:
    """Compute the fraction of predicted citations that are supported."""
    if not predicted_citations:
        return 0.0
    hits = sum(1 for citation in predicted_citations if citation in supported_citations)
    return hits / len(predicted_citations)


def hallucination_rate(total_claims: int, unsupported_claims: int) -> float:
    """Estimate unsupported claim rate."""
    if total_claims <= 0:
        return 0.0
    return unsupported_claims / total_claims


def answer_relevance(query: str, answer: str) -> float:
    """Approximate semantic relevance with token overlap."""
    query_terms = _content_terms(query)
    answer_terms = _content_terms(answer)
    if not query_terms or not answer_terms:
        return 0.0
    return len(query_terms & answer_terms) / len(query_terms)


def estimate_supported_claims(answer: str, supporting_citations: set[str], predicted_citations: list[str]) -> tuple[int, int]:
    """Estimate supported vs unsupported claims from sentence-level citations."""
    sentences = [sentence.strip() for sentence in re.split(r"[.!?]+", answer) if sentence.strip()]
    if not sentences:
        return 0, 0

    supported = 0
    predicted = set(predicted_citations)
    for sentence in sentences:
        if any(citation in sentence for citation in supporting_citations) or predicted & supporting_citations:
            supported += 1
    unsupported = max(0, len(sentences) - supported)
    return len(sentences), unsupported


def _content_terms(text: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOPWORDS
    }
