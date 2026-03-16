import shutil
import uuid
from pathlib import Path

import pandas as pd

from papermind.evaluation.runners import run_retrieval_benchmark


def test_retrieval_benchmark_writes_csv() -> None:
    test_dir = _make_test_dir("retrieval-benchmark")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Graph Neural Networks","abstract":"Graph models for molecules.","categories":["cs.LG"]}\n'
            '{"paper_id":"paper-2","title":"Scientific QA Retrieval","abstract":"Benchmarking sparse retrieval for science.","categories":["cs.IR"]}\n'
        ),
        encoding="utf-8",
    )
    queries_path = test_dir / "queries.jsonl"
    queries_path.write_text(
        '{"query_id":"q1","query":"graph models for molecules"}\n',
        encoding="utf-8",
    )
    qrels_path = test_dir / "qrels.jsonl"
    qrels_path.write_text(
        '{"query_id":"q1","paper_id":"paper-1","relevance":1}\n',
        encoding="utf-8",
    )
    output_csv = test_dir / "retrieval_metrics.csv"

    config = {
        "corpus": {"processed_path": str(processed_path)},
        "retrieval": {
            "modes": ["dense", "bm25", "hybrid", "dense_reranked", "graph", "graph_hybrid"],
            "dense": {
                "backend": "tfidf_fallback",
                "index_path": str(test_dir / "dense.index"),
                "metadata_path": str(test_dir / "dense_meta.pkl"),
            },
            "bm25": {"index_path": str(test_dir / "bm25.pkl")},
            "hybrid": {"alpha": 0.5},
            "graph": {
                "graph_path": str(test_dir / "paper_graph.pkl"),
                "traversal_depth": 2,
                "seed_k": 1,
            },
            "graph_hybrid": {
                "graph_weight": 0.4,
                "hybrid_weight": 0.6,
            },
            "reranker": {
                "backend": "lexical_overlap",
                "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "initial_k": 5,
            },
        },
        "evaluation": {
            "ks": [1, 2],
            "queries_path": str(queries_path),
            "qrels_path": str(qrels_path),
            "output_csv": str(output_csv),
        },
    }

    try:
        run_retrieval_benchmark(config)

        frame = pd.read_csv(output_csv)
        assert set(frame["mode"]) == {"dense", "bm25", "hybrid", "dense_reranked", "graph", "graph_hybrid"}
        assert set(frame["query_id"]) == {"q1"}
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
