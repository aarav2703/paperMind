"""Base retrieval interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

from papermind.processing.schema import RetrievalResult
from papermind.retrieval.workspace import RetrievalWorkspace
from papermind.retrieval.workspace import get_retrieval_workspace


class BaseRetriever(ABC):
    """Abstract interface shared by all retrieval modes."""

    mode_name: str = "base"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        self.config = config
        self.workspace = workspace or get_retrieval_workspace(config)

    @abstractmethod
    def build_index(self) -> None:
        """Build local retrieval artifacts."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        """Retrieve ranked results for a query."""

    def retrieve_batch(self, queries: list[str], top_k: int = 10) -> list[list[RetrievalResult]]:
        """Retrieve results for multiple queries, defaulting to a simple loop."""
        return [self.retrieve(query, top_k=top_k) for query in queries]
