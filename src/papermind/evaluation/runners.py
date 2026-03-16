"""Benchmark runners for retrieval and generation experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from papermind.evaluation.generation_metrics import (
    answer_relevance,
    citation_grounding_precision,
    estimate_supported_claims,
    hallucination_rate,
)
from papermind.evaluation.retrieval_metrics import mrr, ndcg_at_k, recall_at_k
from papermind.llm.generator import GroundedGenerator
from papermind.llm.grounding import extract_citations
from papermind.retrieval.registry import build_retrievers_from_config
from papermind.retrieval.workspace import get_retrieval_workspace
from papermind.utils.jsonl import read_jsonl
from papermind.utils.jsonl import write_jsonl
from papermind.utils.config import load_yaml_config


def run_retrieval_benchmark(config: dict) -> pd.DataFrame:
    """Run retrieval benchmarking over query and qrels JSONL files."""
    output_csv = Path(config["evaluation"]["output_csv"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_md = output_csv.with_suffix(".summary.md")
    summary_by_type_md = output_csv.with_name(f"{output_csv.stem}.by_type.summary.md")

    queries = read_jsonl(config["evaluation"]["queries_path"])
    qrels = read_jsonl(config["evaluation"]["qrels_path"])
    query_meta = {row["query_id"]: row for row in queries}
    relevant_by_query = _group_relevant_ids(qrels)
    workspace = get_retrieval_workspace(config)

    rows: list[dict] = []
    query_texts = [row["query"] for row in queries]
    query_ids = [row["query_id"] for row in queries]
    for mode, retriever in build_retrievers_from_config(config, workspace=workspace).items():
        print(f"[PaperMind] Building index for retrieval mode={mode}")
        retriever.build_index()
        batched_results = retriever.retrieve_batch(query_texts, top_k=max(config["evaluation"]["ks"]))
        for query_id, query_text, results in tqdm(
            zip(query_ids, query_texts, batched_results),
            total=len(query_ids),
            desc=f"Evaluating {mode}",
        ):
            relevant_ids = relevant_by_query.get(query_id, set())
            retrieved_ids = [result.paper_id for result in results]
            for k in config["evaluation"]["ks"]:
                rows.append(
                    {
                        "mode": mode,
                        "query_id": query_id,
                        "query": query_text,
                        "benchmark_type": query_meta.get(query_id, {}).get("benchmark_type", "unknown"),
                        "num_relevant": len(relevant_ids),
                        "k": k,
                        "recall_at_k": recall_at_k(relevant_ids, retrieved_ids, k),
                        "mrr": mrr(relevant_ids, retrieved_ids),
                        "ndcg_at_k": ndcg_at_k(relevant_ids, retrieved_ids, k),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    summary = df.groupby(["mode", "k"])[["recall_at_k", "mrr", "ndcg_at_k"]].mean().round(4)
    summary_by_type = (
        df.groupby(["mode", "benchmark_type", "k"])[["recall_at_k", "mrr", "ndcg_at_k"]].mean().round(4)
    )
    summary_md.write_text(summary.to_string(), encoding="utf-8")
    summary_by_type_md.write_text(summary_by_type.to_string(), encoding="utf-8")
    print(f"Wrote retrieval benchmark results to {output_csv}")
    print(f"Wrote retrieval benchmark summary to {summary_md}")
    print(f"Wrote retrieval benchmark by-type summary to {summary_by_type_md}")
    return df


def run_generation_benchmark(config: dict) -> None:
    """Run grounded generation evaluation and write predictions plus metrics."""
    retrieval_config = load_yaml_config(config["generation"]["retrieval_config_path"])
    retrieval_mode = config["generation"].get("retrieval_mode", "hybrid")
    top_k = int(config["generation"].get("top_k", 3))
    workspace = get_retrieval_workspace(retrieval_config)
    retriever = build_retrievers_from_config(retrieval_config, workspace=workspace)[retrieval_mode]
    retriever.build_index()
    generator = GroundedGenerator(config)

    inputs = read_jsonl(config["evaluation"]["inputs_path"])
    outputs_path = Path(config["evaluation"]["outputs_path"])
    metrics_csv = Path(config["evaluation"]["metrics_csv"])
    summary_md = metrics_csv.with_suffix(".summary.md")
    outputs_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)

    predictions: list[dict] = []
    rows: list[dict] = []
    for item in tqdm(inputs, desc="Running generation benchmark"):
        query_id = item["query_id"]
        query = item["query"]
        retrieved = retriever.retrieve(query, top_k=top_k)
        context = [
            {
                "paper_id": result.paper_id,
                "title": result.metadata.get("title", ""),
                "abstract": result.metadata.get("abstract", ""),
                "score": result.score,
            }
            for result in retrieved
        ]
        prediction = generator.generate(query, context)
        predicted_citations = prediction.get("citations") or extract_citations(prediction["answer"])
        expected_citations = set(item.get("expected_citations", []))
        total_claims, unsupported_claims = estimate_supported_claims(
            prediction["answer"],
            expected_citations,
            predicted_citations,
        )

        predictions.append(
            {
                "query_id": query_id,
                "query": query,
                "answer": prediction["answer"],
                "citations": predicted_citations,
                "retrieved_paper_ids": [entry["paper_id"] for entry in context],
                "context_block": prediction.get("context_block", ""),
            }
        )
        rows.append(
            {
                "query_id": query_id,
                "citation_grounding_precision": citation_grounding_precision(predicted_citations, expected_citations),
                "hallucination_rate": hallucination_rate(total_claims, unsupported_claims),
                "answer_relevance": answer_relevance(query, prediction["answer"]),
            }
        )

    write_jsonl(outputs_path, predictions)
    df = pd.DataFrame(rows)
    df.to_csv(metrics_csv, index=False)
    summary_md.write_text(df.mean(numeric_only=True).round(4).to_string(), encoding="utf-8")
    print(f"Wrote generation predictions to {outputs_path}")
    print(f"Wrote generation benchmark results to {metrics_csv}")
    print(f"Wrote generation benchmark summary to {summary_md}")


def _group_relevant_ids(qrels: list[dict]) -> dict[str, set[str]]:
    """Group positive relevance labels by query id."""
    grouped: dict[str, set[str]] = {}
    for row in qrels:
        if int(row.get("relevance", 0)) <= 0:
            continue
        query_id = row["query_id"]
        grouped.setdefault(query_id, set()).add(row["paper_id"])
    return grouped
