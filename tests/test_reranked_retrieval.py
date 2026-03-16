import shutil
import uuid
from pathlib import Path

from papermind.retrieval.reranked import DenseRerankedRetriever


def test_dense_reranked_retriever_returns_reranker_scores() -> None:
    test_dir = _make_test_dir("dense-reranked")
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
            },
            "reranker": {
                "backend": "lexical_overlap",
                "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "initial_k": 5,
            },
        },
    }

    try:
        retriever = DenseRerankedRetriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph neural networks", top_k=2)

        assert results
        assert results[0].paper_id == "p1"
        assert "reranker_score" in results[0].metadata
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
