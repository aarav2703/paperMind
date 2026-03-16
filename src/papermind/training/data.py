"""Shared training data preparation helpers."""

from __future__ import annotations

from pathlib import Path

from papermind.utils.jsonl import read_jsonl

def load_training_examples(path: str) -> list[dict]:
    """Load serialized training examples from disk."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Training data not found: {resolved}")
    return read_jsonl(resolved)
