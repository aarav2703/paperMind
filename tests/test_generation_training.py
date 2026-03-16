import json
import shutil
import uuid
from pathlib import Path

from papermind.training.generation_data import build_grounded_qa_examples
from papermind.training.lora import GenerationFineTuner
from papermind.utils.jsonl import read_jsonl


def test_build_grounded_qa_examples_creates_instruction_tuning_rows() -> None:
    test_dir = _make_test_dir("generation-data")
    corpus_path, queries_path = _write_demo_inputs(test_dir)

    try:
        examples = build_grounded_qa_examples(
            corpus_path=str(corpus_path),
            queries_path=str(queries_path),
            max_context_papers=2,
        )

        assert examples
        assert "instruction" in examples[0]
        assert "messages" in examples[0]
        assert examples[0]["citations"]
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def test_generation_finetuner_prepare_only_writes_plan_and_datasets() -> None:
    test_dir = _make_test_dir("generation-train")
    corpus_path, queries_path = _write_demo_inputs(test_dir)
    output_dir = test_dir / "outputs"
    train_path = test_dir / "grounded_qa_train.jsonl"
    eval_path = test_dir / "grounded_qa_eval.jsonl"

    config = {
        "training": {
            "mode": "generation",
            "output_dir": str(output_dir),
        },
        "corpus": {
            "processed_path": str(corpus_path),
        },
        "generation": {
            "base_model_name": "mistralai/Mistral-7B-Instruct-v0.2",
            "train_path": str(train_path),
            "eval_path": str(eval_path),
            "execution_mode": "prepare_only",
            "use_lora": True,
            "use_qlora": False,
            "data": {
                "corpus_path": str(corpus_path),
                "queries_path": str(queries_path),
                "max_context_papers": 2,
            },
            "lora": {
                "r": 8,
                "alpha": 16,
                "dropout": 0.1,
                "target_modules": ["q_proj", "v_proj"],
            },
        },
    }

    try:
        trainer = GenerationFineTuner(config)
        trainer.train()

        assert train_path.exists()
        assert eval_path.exists()
        assert (output_dir / "generation_training_plan.json").exists()
        plan = json.loads((output_dir / "generation_training_plan.json").read_text(encoding="utf-8"))
        assert plan["execution_mode"] == "prepare_only"
        assert read_jsonl(train_path)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _write_demo_inputs(test_dir: Path) -> tuple[Path, Path]:
    corpus_path = test_dir / "papers.jsonl"
    corpus_path.write_text(
        (
            '{"paper_id":"paper-1","title":"Scientific QA Retrieval","abstract":"Sparse and hybrid retrieval improve scientific question answering.","categories":["cs.IR"]}\n'
            '{"paper_id":"paper-2","title":"Graph Retrieval","abstract":"Graph expansion helps connect related scientific papers.","categories":["cs.IR"]}\n'
        ),
        encoding="utf-8",
    )
    queries_path = test_dir / "generation_queries.jsonl"
    queries_path.write_text(
        '{"query_id":"g1","query":"Summarize evidence on retrieval methods for scientific QA.","expected_citations":["paper-1","paper-2"]}\n',
        encoding="utf-8",
    )
    return corpus_path, queries_path


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
