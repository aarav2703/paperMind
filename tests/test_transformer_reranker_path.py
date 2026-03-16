import json
import shutil
import types
import uuid
from pathlib import Path
from unittest.mock import patch

from papermind.reranking.cross_encoder import CrossEncoderReranker
from papermind.training.reranker import RerankerFineTuner


def test_cross_encoder_reranker_prefers_model_path_when_present() -> None:
    test_dir = _make_test_dir("transformer-reranker-load")
    model_dir = test_dir / "saved-model"
    model_dir.mkdir(parents=True, exist_ok=True)

    loaded_sources: list[str] = []

    class FakeCrossEncoder:
        def __init__(self, source: str, num_labels: int | None = None) -> None:
            loaded_sources.append(str(source))

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.9 for _ in pairs]

    try:
        with patch.dict("sys.modules", {"sentence_transformers": types.SimpleNamespace(CrossEncoder=FakeCrossEncoder)}):
            reranker = CrossEncoderReranker(
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                backend="auto",
                model_path=str(model_dir),
            )
            reranker.score_pairs("query", ["document"])

        assert loaded_sources == [str(model_dir)]
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_reranker_finetuner_transformer_backend_records_metrics() -> None:
    test_dir = _make_test_dir("transformer-reranker-train")
    corpus_path = test_dir / "papers.jsonl"
    corpus_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Graph Neural Networks","abstract":"Graph models for molecules.","categories":["cs.LG"]}\n'
            '{"paper_id":"paper-2","title":"Scientific QA Retrieval","abstract":"Benchmarking sparse retrieval for science.","categories":["cs.IR"]}\n'
        ),
        encoding="utf-8",
    )
    queries_path = test_dir / "queries.jsonl"
    queries_path.write_text('{"query_id":"q1","query":"graph models for molecules"}\n', encoding="utf-8")
    qrels_path = test_dir / "qrels.jsonl"
    qrels_path.write_text('{"query_id":"q1","paper_id":"paper-1","relevance":1}\n', encoding="utf-8")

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
            "training_backend": "transformer_cross_encoder",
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

    fake_model_path = output_dir / "reranker_cross_encoder"

    class FakeTransformerModel:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.9 for _ in pairs]

    try:
        trainer = RerankerFineTuner(config)
        with patch.object(trainer, "_train_transformer_model", return_value=(FakeTransformerModel(), fake_model_path)):
            trainer.train()

        metrics = json.loads((output_dir / "reranker_metrics.json").read_text(encoding="utf-8"))
        assert metrics["training_backend"] == "transformer_cross_encoder"
        assert metrics["model_artifact"] == str(fake_model_path)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
