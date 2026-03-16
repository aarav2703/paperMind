"""Retrieval-side fine-tuning for a cross-encoder reranker."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score

from papermind.reranking.cross_encoder import LocalPairwiseReranker, _pair_text
from papermind.reranking.dataset import build_reranker_examples, write_reranker_examples
from papermind.training.data import load_training_examples


class RerankerFineTuner:
    """Reranker trainer with lightweight and transformer-backed options."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def train(self) -> None:
        training_config = self.config.get("training", {})
        reranker_config = self.config.get("reranker", {})
        output_dir = Path(training_config.get("output_dir", "outputs/training"))
        output_dir.mkdir(parents=True, exist_ok=True)
        training_backend = reranker_config.get("training_backend", "local")

        train_path = Path(reranker_config["train_path"])
        eval_path = Path(reranker_config["eval_path"])

        if not train_path.exists() or not eval_path.exists():
            self._prepare_datasets(train_path, eval_path)

        train_examples = load_training_examples(str(train_path))
        eval_examples = load_training_examples(str(eval_path))
        if not _has_both_labels(train_examples):
            self._prepare_datasets(train_path, eval_path)
            train_examples = load_training_examples(str(train_path))
            eval_examples = load_training_examples(str(eval_path))

        if training_backend == "transformer_cross_encoder":
            model, model_path = self._train_transformer_model(train_examples, eval_examples, output_dir)
            metrics = self._evaluate_transformer_model(model, eval_examples)
        else:
            model = self._train_local_model(train_examples)
            metrics = self._evaluate_local_model(model, eval_examples)
            model_path = output_dir / "reranker_local.pkl"
            with model_path.open("wb") as handle:
                pickle.dump(model, handle)

        metrics_path = output_dir / "reranker_metrics.json"
        metrics["training_backend"] = training_backend
        metrics["model_artifact"] = str(model_path)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)

        print(f"Saved reranker model to {model_path}")
        print(f"Saved reranker metrics to {metrics_path}")

    def _prepare_datasets(self, train_path: Path, eval_path: Path) -> None:
        data_config = self.config.get("reranker", {}).get("data", {})
        corpus_path = data_config.get("corpus_path", self.config.get("corpus", {}).get("processed_path", "data/processed/papers.jsonl"))
        queries_path = data_config.get("queries_path", "eval/queries/retrieval_queries.jsonl")
        qrels_path = data_config.get("qrels_path", "eval/qrels/retrieval_qrels.jsonl")
        negatives_per_query = int(data_config.get("negatives_per_query", 2))
        bm25_index_path = data_config.get("bm25_index_path", "data/indices/reranker_bm25.pkl")

        examples = build_reranker_examples(
            corpus_path=corpus_path,
            queries_path=queries_path,
            qrels_path=qrels_path,
            negatives_per_query=negatives_per_query,
            bm25_index_path=bm25_index_path,
            config=self.config,
            hard_negative_sources=list(data_config.get("hard_negative_sources", ["bm25", "dense", "graph"])),
        )
        if not examples:
            raise ValueError("No reranker examples were generated.")

        train_examples, eval_examples = _stratified_split_examples(examples)
        write_reranker_examples(train_path, train_examples)
        write_reranker_examples(eval_path, eval_examples)

    def _train_local_model(self, examples: list[dict]) -> LocalPairwiseReranker:
        texts = [_pair_text(example["query"], example["text"]) for example in examples]
        labels = [int(example["label"]) for example in examples]
        if len(set(labels)) < 2:
            raise ValueError("Reranker training requires at least one positive and one negative example.")

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        features = vectorizer.fit_transform(texts)
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
        classifier.fit(features, labels)
        return LocalPairwiseReranker(vectorizer=vectorizer, classifier=classifier)

    def _train_transformer_model(
        self,
        train_examples: list[dict],
        eval_examples: list[dict],
        output_dir: Path,
    ) -> tuple[Any, Path]:
        from torch.utils.data import DataLoader

        from sentence_transformers import InputExample
        from sentence_transformers.cross_encoder import CrossEncoder

        training_config = self.config.get("training", {})
        reranker_config = self.config.get("reranker", {})
        model_dir = output_dir / "reranker_cross_encoder"
        train_rows = [
            InputExample(texts=[example["query"], example["text"]], label=float(example["label"]))
            for example in train_examples
        ]
        if not train_rows:
            raise ValueError("No transformer reranker training rows were available.")

        model = CrossEncoder(reranker_config["model_name"], num_labels=1)
        train_loader = DataLoader(
            train_rows,
            shuffle=True,
            batch_size=int(training_config.get("per_device_train_batch_size", 1)),
        )
        warmup_steps = max(1, int(0.1 * len(train_loader)))
        model.fit(
            train_dataloader=train_loader,
            evaluator=None,
            epochs=int(training_config.get("num_train_epochs", 1)),
            warmup_steps=warmup_steps,
            output_path=str(model_dir),
            use_amp=bool(training_config.get("fp16", False)),
            show_progress_bar=False,
        )
        return model, model_dir

    def _evaluate_local_model(self, model: LocalPairwiseReranker, examples: list[dict]) -> dict:
        pairs = [(example["query"], example["text"]) for example in examples]
        labels = [int(example["label"]) for example in examples]
        scores = model.predict(pairs)
        predictions = [1 if score >= 0.5 else 0 for score in scores]
        return {
            "num_eval_examples": len(examples),
            "accuracy": float(accuracy_score(labels, predictions)),
            "average_precision": float(average_precision_score(labels, scores)) if len(set(labels)) > 1 else 0.0,
        }

    def _evaluate_transformer_model(self, model: Any, examples: list[dict]) -> dict:
        pairs = [(example["query"], example["text"]) for example in examples]
        labels = [int(example["label"]) for example in examples]
        scores = [float(score) for score in model.predict(pairs)]
        predictions = [1 if score >= 0.5 else 0 for score in scores]
        return {
            "num_eval_examples": len(examples),
            "accuracy": float(accuracy_score(labels, predictions)),
            "average_precision": float(average_precision_score(labels, scores)) if len(set(labels)) > 1 else 0.0,
        }


def _stratified_split_examples(examples: list[dict], train_fraction: float = 0.8) -> tuple[list[dict], list[dict]]:
    """Split examples while preserving label diversity when possible."""
    positives = [example for example in examples if int(example["label"]) == 1]
    negatives = [example for example in examples if int(example["label"]) == 0]

    if not positives or not negatives:
        split_idx = max(1, int(train_fraction * len(examples)))
        train_examples = examples[:split_idx]
        eval_examples = examples[split_idx:] if split_idx < len(examples) else examples[:1]
        return train_examples, eval_examples

    if len(positives) == 1 and len(negatives) == 1:
        return positives + negatives, positives[:]

    pos_train_count = min(len(positives), max(1, int(round(train_fraction * len(positives)))))
    neg_train_count = min(len(negatives), max(1, int(round(train_fraction * len(negatives)))))

    if pos_train_count == len(positives) and len(positives) > 1:
        pos_train_count -= 1
    if neg_train_count == len(negatives) and len(negatives) > 1:
        neg_train_count -= 1

    train_examples = positives[:pos_train_count] + negatives[:neg_train_count]
    eval_examples = positives[pos_train_count:] + negatives[neg_train_count:]

    if len({int(example["label"]) for example in train_examples}) < 2:
        train_examples = positives[:1] + negatives[:1]
        eval_examples = positives[1:] + negatives[1:]

    if not eval_examples:
        eval_examples = train_examples[-1:]
        train_examples = train_examples[:-1] or train_examples

    return train_examples, eval_examples


def _has_both_labels(examples: list[dict]) -> bool:
    return len({int(example["label"]) for example in examples}) >= 2
