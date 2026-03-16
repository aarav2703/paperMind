import shutil
import uuid
from pathlib import Path

from papermind.ingestion.corpus import CorpusBuilder
from papermind.retrieval.bm25 import BM25Retriever
from papermind.utils.jsonl import read_jsonl


def test_corpus_builder_writes_processed_records() -> None:
    test_dir = _make_test_dir("ingest")
    raw_path = test_dir / "raw.jsonl"
    raw_path.write_text(
        '{"paper_id":"p1","title":"Neural Retrieval","abstract":"Dense retrieval for science.","authors":["A"],"year":2024,"categories":["cs.CL"],"citations":[]}\n',
        encoding="utf-8",
    )
    processed_path = test_dir / "processed.jsonl"

    config = {
        "corpus": {
            "raw_path": str(raw_path),
            "processed_path": str(processed_path),
            "chunk_size": 32,
            "chunk_overlap": 8,
        }
    }

    try:
        CorpusBuilder.from_config(config).build()

        records = read_jsonl(processed_path)
        assert len(records) == 1
        assert records[0]["paper_id"] == "p1"
        assert records[0]["chunked_text"]
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_bm25_retrieves_best_matching_paper() -> None:
    test_dir = _make_test_dir("bm25")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"p1","title":"Graph Neural Networks","abstract":"Molecular property prediction with graph neural networks.","categories":["cs.LG"]}\n'
            '{"paper_id":"p2","title":"Machine Translation","abstract":"Sequence to sequence translation methods.","categories":["cs.CL"]}\n'
        ),
        encoding="utf-8",
    )
    index_path = test_dir / "bm25.pkl"
    config = {
        "corpus": {"processed_path": str(processed_path)},
        "retrieval": {"bm25": {"index_path": str(index_path)}},
    }

    try:
        retriever = BM25Retriever(config)
        retriever.build_index()
        results = retriever.retrieve("graph neural networks", top_k=2)

        assert results
        assert results[0].paper_id == "p1"
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
