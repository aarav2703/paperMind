"""Chunking logic for abstracts and future full-text support."""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 64) -> list[str]:
    """Return simple character-based chunks as a starter baseline."""
    if not text:
        return []

    step = max(1, chunk_size - chunk_overlap)
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]
