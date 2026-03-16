"""Request and response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Scientific search or QA request."""

    query: str = Field(..., description="User query for retrieval or grounded generation.")
    top_k: int = Field(5, ge=1, le=50)


class QueryResponse(BaseModel):
    """API response containing a placeholder answer and retrieval metadata."""

    query: str
    answer: str
    citations: list[str]
    retrieval_mode: str
