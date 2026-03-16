"""Citation-grounding helpers."""

from __future__ import annotations

import re


CITATION_PATTERN = re.compile(r"\[([^\]]+)\]")


def attach_citations(answer_text: str, citations: list[str]) -> str:
    """Append simple citation markers to an answer."""
    if not citations:
        return answer_text
    return f"{answer_text} " + " ".join(f"[{citation}]" for citation in citations)


def extract_citations(text: str) -> list[str]:
    """Extract bracketed citation ids from generated text."""
    citations: list[str] = []
    for match in CITATION_PATTERN.findall(text):
        citations.extend(part.strip() for part in match.split(",") if part.strip())
    return citations


def build_context_block(context: list[dict]) -> str:
    """Format retrieved evidence into a readable context block."""
    blocks: list[str] = []
    for item in context:
        blocks.append(
            f"[{item.get('paper_id')}] {item.get('title', '')}: {item.get('abstract', '')}".strip()
        )
    return "\n".join(blocks)
