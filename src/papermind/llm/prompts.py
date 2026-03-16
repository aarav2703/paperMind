"""Prompt templates for citation-grounded scientific generation."""

GROUNDED_QA_PROMPT = """You are a scientific literature assistant.
Answer using only the provided evidence snippets.
Every substantive claim must include a citation marker.
If the evidence is insufficient, say so clearly."""


def build_grounded_user_prompt(question: str, context_block: str) -> str:
    """Build the user prompt for grounded generation."""
    return f"Question: {question}\n\nEvidence:\n{context_block}\n\nAnswer with citations:"
