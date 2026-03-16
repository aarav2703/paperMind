import shutil
import uuid
from pathlib import Path

from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.hybrid import HybridRetriever


def test_dense_retriever_ranks_matching_document_first() -> None:
    test_dir = _make_test_dir("dense")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"p1","title":"Graph Neural Networks","abstract":"Molecular property prediction with graph neural networks.","categories":["cs.LG"]}\n'
            '{"paper_id":"p2","title":"Machine Translation","abstract":"Sequence to sequence translation methods.","categories":["cs.CL"]}\n'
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
            }
        },
    }

    try:
        retriever = DenseRetriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph neural networks", top_k=2)

        assert results
        assert results[0].paper_id == "p1"
        assert results[0].metadata["backend"] == "tfidf_fallback"
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_hybrid_retriever_combines_dense_and_sparse_results() -> None:
    test_dir = _make_test_dir("hybrid")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"p1","title":"Graph Neural Networks","abstract":"Molecular property prediction with graph neural networks.","categories":["cs.LG"]}\n'
            '{"paper_id":"p2","title":"Scientific Retrieval","abstract":"Sparse retrieval for scientific question answering.","categories":["cs.IR"]}\n'
        ),
        encoding="utf-8",
    )

    config = {
        "corpus": {"processed_path": str(processed_path)},
        "retrieval": {
            "hybrid": {"alpha": 0.5},
            "dense": {
                "backend": "tfidf_fallback",
                "index_path": str(test_dir / "dense.index"),
                "metadata_path": str(test_dir / "dense_meta.pkl"),
            },
            "bm25": {"index_path": str(test_dir / "bm25.pkl")},
        },
    }

    try:
        retriever = HybridRetriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph neural networks", top_k=2)

        assert results
        assert results[0].paper_id == "p1"
        assert "dense_score" in results[0].metadata
        assert "bm25_score" in results[0].metadata
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
