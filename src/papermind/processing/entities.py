"""Lightweight heuristic scientific entity extraction for graph construction."""

from __future__ import annotations

import re
from typing import Callable

from papermind.processing.schema import PaperRecord

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "the",
    "this",
    "to",
    "using",
    "with",
}
GENERIC_DATASET_PHRASES = {
    "a benchmark",
    "a corpus",
    "a dataset",
    "a task",
    "and dataset",
    "and task",
    "benchmark dataset",
    "challenging task",
    "for task",
    "new benchmark",
    "new dataset",
    "of task",
    "on benchmark",
    "our benchmark",
    "our dataset",
    "shared task",
    "the benchmark",
    "the dataset",
    "the task",
    "this dataset",
    "this task",
}
GENERIC_CONCEPT_PHRASES = {
    "we introduce",
    "we present",
    "we propose",
    "we show that",
    "have demonstrated remarkable",
}
GENERIC_CONCEPT_PREFIXES = {
    "a",
    "an",
    "our",
    "that",
    "the",
    "these",
    "this",
    "we",
}
METHOD_PATTERNS = [
    r"\bbert\b",
    r"\broberta\b",
    r"\btransformer(?:s)?\b",
    r"\bseq2seq\b",
    r"\bsequence[- ]to[- ]sequence\b",
    r"\bbilstm\b",
    r"\blstm\b",
    r"\bcnn\b",
    r"\bgraph neural network(?:s)?\b",
    r"\bsvm\b",
    r"\bnaive bayes\b",
    r"\blogistic regression\b",
    r"\brandom forest\b",
    r"\bmulti-task learning\b",
    r"\bsurvival analysis\b",
    r"\battention\b",
]
DATASET_PATTERNS = [
    r"\b[a-z0-9-]+\s+dataset\b",
    r"\b[a-z0-9-]+\s+benchmark\b",
    r"\b[a-z0-9-]+\s+corpus\b",
    r"\b[a-z0-9-]+\s+task\b",
    r"\bbiorelex\b",
    r"\bpubmed\b",
    r"\bsemeval(?:-\d{4})?\b",
    r"\btrec\b",
    r"\bkinnews\b",
    r"\bkirnews\b",
]
CONCEPT_BIGRAM = re.compile(r"\b([a-z][a-z0-9-]+(?:\s+[a-z][a-z0-9-]+){0,2})\b")


def extract_entities(record: PaperRecord) -> dict[str, list[str]]:
    """Extract graph-relevant entities from a paper record using heuristics."""
    text = f"{record.title}. {record.abstract}".lower()
    methods = _extract_pattern_entities(
        text,
        METHOD_PATTERNS,
        max_items=8,
        normalizer=_normalize_method,
        predicate=_is_informative_method,
    )
    datasets = _extract_pattern_entities(
        text,
        DATASET_PATTERNS,
        max_items=8,
        normalizer=_normalize_dataset,
        predicate=_is_informative_dataset,
    )
    concepts = _extract_concepts(record.title, record.abstract, methods, datasets)
    return {
        "concepts": concepts,
        "methods": methods,
        "datasets": datasets,
    }


def _extract_pattern_entities(
    text: str,
    patterns: list[str],
    max_items: int,
    *,
    normalizer: Callable[[str], str] | None = None,
    predicate: Callable[[str], bool] | None = None,
) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            entity = " ".join(match.group(0).split()).strip().lower()
            if normalizer is not None:
                entity = normalizer(entity)
            if predicate is not None and not predicate(entity):
                continue
            if entity and entity not in found:
                found.append(entity)
            if len(found) >= max_items:
                return found
    return found


def _extract_concepts(title: str, abstract: str, methods: list[str], datasets: list[str]) -> list[str]:
    source = f"{title}. {abstract}".lower()
    concepts: list[str] = []
    banned = set(methods) | set(datasets)
    for match in CONCEPT_BIGRAM.finditer(source):
        phrase = " ".join(match.group(1).split()).strip()
        tokens = phrase.split()
        if len(tokens) < 2:
            continue
        if phrase in GENERIC_CONCEPT_PHRASES:
            continue
        if tokens[0] in GENERIC_CONCEPT_PREFIXES:
            continue
        if sum(token in STOPWORDS for token in tokens) > 1:
            continue
        if phrase in banned or phrase in concepts:
            continue
        concepts.append(phrase)
        if len(concepts) >= 12:
            break
    return concepts


def _normalize_method(entity: str) -> str:
    replacements = {
        "graph neural networks": "graph neural network",
        "transformers": "transformer",
    }
    return replacements.get(entity, entity)


def _normalize_dataset(entity: str) -> str:
    return " ".join(entity.split()).strip().lower()


def _is_informative_method(entity: str) -> bool:
    return bool(entity)


def _is_informative_dataset(entity: str) -> bool:
    if not entity or entity in GENERIC_DATASET_PHRASES:
        return False
    tokens = entity.split()
    return len(tokens) >= 1 and any(token not in STOPWORDS for token in tokens)
