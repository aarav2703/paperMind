"""Dataset preparation helpers for grounded generation fine-tuning."""

from __future__ import annotations

from pathlib import Path

from papermind.llm.generator import GroundedGenerator
from papermind.llm.grounding import attach_citations, build_context_block
from papermind.llm.prompts import GROUNDED_QA_PROMPT
from papermind.processing.entities import extract_entities
from papermind.processing.schema import PaperRecord
from papermind.utils.jsonl import read_jsonl, write_jsonl


def build_grounded_qa_examples(
    corpus_path: str,
    queries_path: str,
    max_context_papers: int = 3,
    generator_config: dict | None = None,
) -> list[dict]:
    """Build grounded QA supervision examples from citation-labeled queries."""
    corpus_rows = read_jsonl(corpus_path)
    queries = read_jsonl(queries_path)
    paper_lookup = {row["paper_id"]: row for row in corpus_rows}
    generator = GroundedGenerator(generator_config or {"grounding": {"max_citations_per_claim": max_context_papers}})

    examples: list[dict] = []
    for query_row in queries:
        expected_citations = list(query_row.get("expected_citations", []))[:max_context_papers]
        context = []
        for paper_id in expected_citations:
            paper = paper_lookup.get(paper_id)
            if not paper:
                continue
            context.append(
                {
                    "paper_id": paper_id,
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", ""),
                }
            )
        if not context:
            continue

        response = generator.generate(query_row["query"], context)
        examples.append(
            {
                "query_id": query_row["query_id"],
                "instruction": GROUNDED_QA_PROMPT,
                "question": query_row["query"],
                "context": build_context_block(context),
                "answer": response["answer"],
                "citations": response["citations"],
                "messages": [
                    {"role": "system", "content": GROUNDED_QA_PROMPT},
                    {
                        "role": "user",
                        "content": f"Question: {query_row['query']}\n\nEvidence:\n{build_context_block(context)}",
                    },
                    {"role": "assistant", "content": response["answer"]},
                ],
            }
        )

    return examples


def build_instruction_sft_examples(
    corpus_path: str,
    max_examples: int = 5000,
    max_compare_pairs: int = 500,
) -> list[dict]:
    """Build weakly supervised citation-grounded SFT examples from the corpus."""
    records = [PaperRecord.from_dict(row) for row in read_jsonl(corpus_path)]
    examples: list[dict] = []

    for record in records:
        examples.extend(_single_paper_examples(record))
        if len(examples) >= max_examples:
            return examples[:max_examples]

    compare_examples = _compare_examples(records, max_compare_pairs=max_compare_pairs)
    examples.extend(compare_examples)
    return examples[:max_examples]


def write_grounded_qa_examples(path: str | Path, examples: list[dict]) -> None:
    """Persist grounded QA examples to JSONL."""
    write_jsonl(path, examples)


def _single_paper_examples(record: PaperRecord) -> list[dict]:
    entities = extract_entities(record)
    context = [{"paper_id": record.paper_id, "title": record.title, "abstract": record.abstract}]
    context_block = build_context_block(context)
    examples = [
        _format_example(
            query_id=f"{record.paper_id}_summary",
            question=f"Summarize the main contribution of {record.title}.",
            answer=attach_citations(record.abstract.strip(), [record.paper_id]),
            context=context_block,
            citations=[record.paper_id],
            task_type="summary",
            source_paper_ids=[record.paper_id],
        ),
        _format_example(
            query_id=f"{record.paper_id}_problem",
            question=f"What problem does {record.title} address?",
            answer=attach_citations(_problem_statement(record), [record.paper_id]),
            context=context_block,
            citations=[record.paper_id],
            task_type="problem",
            source_paper_ids=[record.paper_id],
        ),
    ]

    if entities["methods"]:
        method_text = f"This paper uses {', '.join(entities['methods'][:3])}."
        examples.append(
            _format_example(
                query_id=f"{record.paper_id}_methods",
                question=f"What methods are used in {record.title}?",
                answer=attach_citations(method_text, [record.paper_id]),
                context=context_block,
                citations=[record.paper_id],
                task_type="methods",
                source_paper_ids=[record.paper_id],
            )
        )
    if entities["datasets"]:
        dataset_text = f"This paper evaluates on {', '.join(entities['datasets'][:3])}."
        examples.append(
            _format_example(
                query_id=f"{record.paper_id}_datasets",
                question=f"What datasets or benchmarks are used in {record.title}?",
                answer=attach_citations(dataset_text, [record.paper_id]),
                context=context_block,
                citations=[record.paper_id],
                task_type="datasets",
                source_paper_ids=[record.paper_id],
            )
        )
    return examples


def _compare_examples(records: list[PaperRecord], max_compare_pairs: int) -> list[dict]:
    examples: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i, first in enumerate(records):
        for second in records[i + 1 :]:
            if not set(first.categories) & set(second.categories):
                continue
            pair = tuple(sorted((first.paper_id, second.paper_id)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            context = [
                {"paper_id": first.paper_id, "title": first.title, "abstract": first.abstract},
                {"paper_id": second.paper_id, "title": second.title, "abstract": second.abstract},
            ]
            answer = (
                f"{first.title} focuses on {first.abstract.strip()} {attach_citations('', [first.paper_id]).strip()} "
                f"In contrast, {second.title} studies {second.abstract.strip().lower()} {attach_citations('', [second.paper_id]).strip()}"
            )
            examples.append(
                _format_example(
                    query_id=f"compare_{first.paper_id}_{second.paper_id}",
                    question=f"Compare {first.title} and {second.title}.",
                    answer=answer.strip(),
                    context=build_context_block(context),
                    citations=[first.paper_id, second.paper_id],
                    task_type="compare",
                    source_paper_ids=[first.paper_id, second.paper_id],
                )
            )
            if len(examples) >= max_compare_pairs:
                return examples
    return examples


def _format_example(
    query_id: str,
    question: str,
    answer: str,
    context: str,
    citations: list[str],
    task_type: str,
    source_paper_ids: list[str],
) -> dict:
    return {
        "query_id": query_id,
        "instruction": GROUNDED_QA_PROMPT,
        "question": question,
        "context": context,
        "answer": answer,
        "citations": citations,
        "task_type": task_type,
        "source_paper_ids": source_paper_ids,
        "messages": [
            {"role": "system", "content": GROUNDED_QA_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{context}"},
            {"role": "assistant", "content": answer},
        ],
    }


def _problem_statement(record: PaperRecord) -> str:
    first_sentence = record.abstract.split(".")[0].strip()
    if first_sentence:
        return first_sentence.rstrip(".") + "."
    return f"The paper addresses the task described in {record.title}."
