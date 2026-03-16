import shutil
import uuid
from pathlib import Path

from papermind.retrieval.fusion import GraphHybridFusionRetriever
from papermind.retrieval.graph_retrieval import GraphRetriever


def test_graph_retriever_expands_from_seed_papers() -> None:
    test_dir = _make_test_dir("graph")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Graph Neural Networks","abstract":"Graph models for molecules.","authors":["Alice"],"categories":["cs.LG"],"citations":["paper-2"]}\n'
            '{"paper_id":"paper-2","title":"Molecule Benchmarks","abstract":"Benchmarks for molecular prediction.","authors":["Bob"],"categories":["cs.LG"],"citations":[]}\n'
            '{"paper_id":"paper-3","title":"Machine Translation","abstract":"Sequence models for translation.","authors":["Carol"],"categories":["cs.CL"],"citations":[]}\n'
        ),
        encoding="utf-8",
    )
    config = {
        "corpus": {"processed_path": str(processed_path)},
        "retrieval": {
            "bm25": {"index_path": str(test_dir / "bm25.pkl")},
            "graph": {
                "graph_path": str(test_dir / "paper_graph.pkl"),
                "traversal_depth": 2,
                "seed_k": 1,
            },
        },
    }

    try:
        retriever = GraphRetriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph models molecules", top_k=3)

        paper_ids = [result.paper_id for result in results]
        assert "paper-1" in paper_ids
        assert "paper-2" in paper_ids
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_graph_hybrid_fusion_returns_graph_and_hybrid_metadata() -> None:
    test_dir = _make_test_dir("graph-hybrid")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Graph Neural Networks","abstract":"Graph models for molecules.","authors":["Alice"],"categories":["cs.LG"],"citations":["paper-2"]}\n'
            '{"paper_id":"paper-2","title":"Molecule Benchmarks","abstract":"Benchmarks for molecular prediction.","authors":["Bob"],"categories":["cs.LG"],"citations":[]}\n'
            '{"paper_id":"paper-3","title":"Machine Translation","abstract":"Sequence models for translation.","authors":["Carol"],"categories":["cs.CL"],"citations":[]}\n'
        ),
        encoding="utf-8",
    )
    config = {
        "corpus": {"processed_path": str(processed_path)},
        "retrieval": {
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
        },
    }

    try:
        retriever = GraphHybridFusionRetriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph models molecules", top_k=3)

        assert results
        assert "graph_score" in results[0].metadata
        assert "hybrid_score" in results[0].metadata
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
