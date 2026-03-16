"""Minimal FastAPI app for local development."""

from __future__ import annotations

from fastapi import FastAPI

from papermind.api.schemas import QueryRequest, QueryResponse

app = FastAPI(title="PaperMind API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Return a simple liveness response."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Placeholder endpoint for grounded scientific QA."""
    return QueryResponse(
        query=request.query,
        answer="PaperMind API placeholder response.",
        citations=["paper-1"],
        retrieval_mode="hybrid",
    )
