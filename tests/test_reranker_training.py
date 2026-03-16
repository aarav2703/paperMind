import json
import shutil
import uuid
from pathlib import Path

from papermind.reranking.dataset import build_reranker_examples
from papermind.training.reranker import RerankerFineTuner
from papermind.utils.jsonl import read_jsonl


def test_build_reranker_examples_creates_positive_and_negative_pairs() -> None:
    test_dir = _make_test_dir("reranker-dataset")
    corpus_path, queries_path, qrels_path = _write_demo_inputs(test_dir)

    try:
        examples = build_reranker_examples(
            corpus_path=str(corpus_path),
            queries_path=str(queries_path),
            qrels_path=str(qrels_path),
            negatives_per_query=1,
            bm25_index_path=str(test_dir / "bm25.pkl"),
        )

        labels = {example["label"] for example in examples}
        assert labels == {0, 1}
        assert any(example["paper_id"] == "paper-1" and example["label"] == 1 for example in examples)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_reranker_finetuner_writes_model_and_metrics() -> None:
    test_dir = _make_test_dir("reranker-train")
    corpus_path, queries_path, qrels_path = _write_demo_inputs(test_dir)
    output_dir = test_dir / "outputs"
    train_path = test_dir / "reranker_train.jsonl"
    eval_path = test_dir / "reranker_eval.jsonl"

    config = {
        "training": {
            "mode": "reranker",
            "output_dir": str(output_dir),
        },
        "corpus": {
            "processed_path": str(corpus_path),
        },
        "reranker": {
            "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "train_path": str(train_path),
            "eval_path": str(eval_path),
            "data": {
                "corpus_path": str(corpus_path),
                "queries_path": str(queries_path),
                "qrels_path": str(qrels_path),
                "negatives_per_query": 1,
                "bm25_index_path": str(test_dir / "bm25.pkl"),
            },
        },
    }

    try:
        trainer = RerankerFineTuner(config)
        trainer.train()

        assert train_path.exists()
        assert eval_path.exists()
        assert (output_dir / "reranker_local.pkl").exists()
        metrics = json.loads((output_dir / "reranker_metrics.json").read_text(encoding="utf-8"))
        assert "accuracy" in metrics
        assert read_jsonl(train_path)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _write_demo_inputs(test_dir: Path) -> tuple[Path, Path, Path]:
    corpus_path = test_dir / "papers.jsonl"
    corpus_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Graph Neural Networks","abstract":"Graph models for molecules.","categories":["cs.LG"]}\n'
            '{"paper_id":"paper-2","title":"Scientific QA Retrieval","abstract":"Benchmarking sparse retrieval for science.","categories":["cs.IR"]}\n'
            '{"paper_id":"paper-3","title":"Machine Translation","abstract":"Sequence models for translation.","categories":["cs.CL"]}\n'
        ),
        encoding="utf-8",
    )
    queries_path = test_dir / "queries.jsonl"
    queries_path.write_text('{"query_id":"q1","query":"graph models for molecules"}\n', encoding="utf-8")
    qrels_path = test_dir / "qrels.jsonl"
    qrels_path.write_text('{"query_id":"q1","paper_id":"paper-1","relevance":1}\n', encoding="utf-8")
    return corpus_path, queries_path, qrels_path


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
