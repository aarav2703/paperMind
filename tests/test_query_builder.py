import json
import shutil
import uuid
from pathlib import Path

from papermind.evaluation.query_builder import RetrievalBenchmarkBuilder
from papermind.utils.jsonl import read_jsonl


def test_query_builder_creates_multiple_resume_ready_query_types() -> None:
    test_dir = _make_test_dir("query-builder")
    corpus_path = test_dir / "papers.jsonl"
    queries_path = test_dir / "queries.jsonl"
    qrels_path = test_dir / "qrels.jsonl"
    metadata_path = test_dir / "metadata.json"

    corpus_path.write_text(
        (
            '{"paper_id":"p1","title":"Transformer Methods for Question Answering","abstract":"We study transformer models for question answering in scientific domains.","authors":["Alice Smith","Bob Lee"],"categories":["cs.CL","cs.IR"],"primary_category":"cs.CL"}\n'
            '{"paper_id":"p2","title":"Benchmarking Transformer Models for Question Answering","abstract":"Transformer systems improve question answering benchmarks.","authors":["Alice Smith"],"categories":["cs.CL","cs.IR"],"primary_category":"cs.CL"}\n'
            '{"paper_id":"p3","title":"Graph Neural Networks for Molecule Prediction","abstract":"Graph neural network methods improve molecular prediction tasks.","authors":["Carol Jones"],"categories":["cs.LG"],"primary_category":"cs.LG"}\n'
        ),
        encoding="utf-8",
    )

    try:
        builder = RetrievalBenchmarkBuilder(
            corpus_path=str(corpus_path),
            queries_path=str(queries_path),
            qrels_path=str(qrels_path),
            metadata_path=str(metadata_path),
            seed=42,
            max_lexical_queries=1,
            max_author_queries=1,
            max_method_queries=1,
            max_concept_queries=1,
            max_method_concept_queries=1,
            max_category_queries=1,
        )
        summary = builder.build()

        queries = read_jsonl(queries_path)
        qrels = read_jsonl(qrels_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        benchmark_types = {row["benchmark_type"] for row in queries}

        assert summary["num_queries"] >= 4
        assert {"lexical_seed", "author", "method", "category"} <= benchmark_types
        assert metadata["query_types"]["author"]["num_queries"] == 1
        assert any(row["query"].startswith("papers by Alice Smith") for row in queries)
        assert any(row["query"].startswith("papers using transformer") for row in queries)
        assert any(row["query"].startswith("papers in cs.IR") for row in queries)
        assert len(qrels) >= len(queries)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
