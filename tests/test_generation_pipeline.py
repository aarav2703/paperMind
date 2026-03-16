import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from papermind.evaluation.runners import run_generation_benchmark
from papermind.llm.generator import GroundedGenerator
from papermind.llm.grounding import extract_citations


def test_extract_citations_reads_bracketed_ids() -> None:
    citations = extract_citations("Evidence suggests strong retrieval performance [paper-1, paper-2].")
    assert citations == ["paper-1", "paper-2"]


def test_generation_benchmark_writes_predictions_and_metrics() -> None:
    test_dir = _make_test_dir("generation")
    processed_path = test_dir / "papers.jsonl"
    processed_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Scientific QA Retrieval","abstract":"Sparse and hybrid retrieval improve scientific question answering.","authors":["A"],"categories":["cs.IR"],"citations":[]}\n'
            '{"paper_id":"paper-2","title":"Machine Translation","abstract":"Sequence models support translation tasks.","authors":["B"],"categories":["cs.CL"],"citations":[]}\n'
        ),
        encoding="utf-8",
    )
    queries_path = test_dir / "generation_queries.jsonl"
    queries_path.write_text(
        '{"query_id":"g1","query":"Summarize evidence on retrieval methods for scientific QA.","expected_citations":["paper-1"]}\n',
        encoding="utf-8",
    )

    retrieval_config_path = test_dir / "retrieval.yaml"
    retrieval_config_path.write_text(
        yaml.safe_dump(
            {
                "corpus": {"processed_path": str(processed_path)},
                "retrieval": {
                    "modes": ["hybrid"],
                    "dense": {
                        "backend": "tfidf_fallback",
                        "index_path": str(test_dir / "dense.index"),
                        "metadata_path": str(test_dir / "dense_meta.pkl"),
                    },
                    "bm25": {"index_path": str(test_dir / "bm25.pkl")},
                    "hybrid": {"alpha": 0.5},
                },
                "evaluation": {"ks": [1]},
            }
        ),
        encoding="utf-8",
    )

    config = {
        "generation": {
            "retrieval_config_path": str(retrieval_config_path),
            "retrieval_mode": "hybrid",
            "top_k": 2,
        },
        "grounding": {
            "max_citations_per_claim": 2,
        },
        "evaluation": {
            "inputs_path": str(queries_path),
            "outputs_path": str(test_dir / "generation_predictions.jsonl"),
            "metrics_csv": str(test_dir / "generation_metrics.csv"),
        },
    }

    try:
        run_generation_benchmark(config)

        metrics = pd.read_csv(test_dir / "generation_metrics.csv")
        predictions = (test_dir / "generation_predictions.jsonl").read_text(encoding="utf-8")
        assert not metrics.empty
        assert "answer_relevance" in metrics.columns
        assert "paper-1" in predictions
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_grounded_generator_can_use_huggingface_backend_with_fallback_mock() -> None:
    config = {
        "generation": {
            "provider": "huggingface",
            "model_name": "dummy-model",
            "max_new_tokens": 32,
            "temperature": 0.0,
        },
        "grounding": {
            "max_citations_per_claim": 2,
        },
    }
    context = [
        {
            "paper_id": "paper-1",
            "title": "Scientific QA Retrieval",
            "abstract": "Sparse and hybrid retrieval improve scientific question answering.",
        }
    ]

    fake_pipeline = lambda prompt, **kwargs: [{"generated_text": prompt + " Scientific QA retrieval improves results [paper-1]"}]
    with patch.object(GroundedGenerator, "_load_pipeline", return_value=fake_pipeline):
        result = GroundedGenerator(config).generate("Summarize evidence on retrieval.", context)

    assert result["provider"] == "huggingface"
    assert result["citations"] == ["paper-1"]


def test_grounded_generator_loads_adapter_aware_pipeline() -> None:
    config = {
        "generation": {
            "provider": "huggingface",
            "model_name": "base-model",
            "adapter_path": "adapter-dir",
            "torch_dtype": "float16",
            "device_map": "auto",
            "local_files_only": True,
        }
    }

    created = {}

    class FakeTokenizer:
        pad_token = None
        eos_token = "</s>"

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(source: str, **kwargs):
            created["tokenizer_source"] = source
            created["tokenizer_kwargs"] = kwargs
            return FakeTokenizer()

    class FakeAutoPeftModelForCausalLM:
        @staticmethod
        def from_pretrained(source: str, **kwargs):
            created["adapter_source"] = source
            return "adapter-model"

    def fake_pipeline(task: str, model=None, tokenizer=None):
        created["pipeline_task"] = task
        created["pipeline_model"] = model
        created["pipeline_tokenizer"] = tokenizer
        return lambda prompt, **kwargs: [{"generated_text": prompt + " answer [paper-1]"}]

    with patch("papermind.llm.generator.Path.exists", return_value=True), patch.dict(
        "sys.modules",
        {
            "transformers": type(
                "FakeTransformers",
                (),
                {
                    "AutoModelForCausalLM": object,
                    "AutoTokenizer": FakeAutoTokenizer,
                    "pipeline": fake_pipeline,
                },
            ),
            "torch": type("FakeTorch", (), {"float16": "float16"}),
            "peft": type("FakePeft", (), {"AutoPeftModelForCausalLM": FakeAutoPeftModelForCausalLM}),
        },
    ):
        generator = GroundedGenerator(config)
        pipe = generator._load_pipeline()

    assert pipe is not None
    assert created["tokenizer_source"] == "adapter-dir"
    assert created["tokenizer_kwargs"]["local_files_only"] is True
    assert created["adapter_source"] == "adapter-dir"
    assert created["pipeline_task"] == "text-generation"


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
