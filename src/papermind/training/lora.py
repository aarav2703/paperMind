"""Generation-side LoRA / QLoRA fine-tuning scaffold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from papermind.training.data import load_training_examples
from papermind.training.generation_data import build_grounded_qa_examples, build_instruction_sft_examples, write_grounded_qa_examples


class GenerationFineTuner:
    """Prepare and optionally run grounded QA fine-tuning with PEFT."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def train(self) -> None:
        training_config = self.config.get("training", {})
        generation_config = self.config.get("generation", {})
        output_dir = Path(training_config.get("output_dir", "outputs/training"))
        output_dir.mkdir(parents=True, exist_ok=True)

        train_path = Path(generation_config["train_path"])
        eval_path = Path(generation_config["eval_path"])
        if not train_path.exists() or not eval_path.exists():
            self._prepare_datasets(train_path, eval_path)

        train_examples = load_training_examples(str(train_path))
        eval_examples = load_training_examples(str(eval_path))

        training_plan = {
            "base_model_name": generation_config["base_model_name"],
            "use_lora": bool(generation_config.get("use_lora", True)),
            "use_qlora": bool(generation_config.get("use_qlora", False)),
            "num_train_examples": len(train_examples),
            "num_eval_examples": len(eval_examples),
            "target_modules": generation_config.get("lora", {}).get("target_modules", []),
            "execution_mode": generation_config.get("execution_mode", "prepare_only"),
        }

        plan_path = output_dir / "generation_training_plan.json"
        with plan_path.open("w", encoding="utf-8") as handle:
            json.dump(training_plan, handle, indent=2)

        execution_mode = generation_config.get("execution_mode", "prepare_only")
        if execution_mode == "prepare_only":
            print(f"Prepared grounded QA datasets and wrote training plan to {plan_path}")
            return

        self._run_hf_training(train_examples, eval_examples, output_dir)

    def _prepare_datasets(self, train_path: Path, eval_path: Path) -> None:
        generation_config = self.config.get("generation", {})
        data_config = generation_config.get("data", {})
        corpus_path = data_config.get("corpus_path", self.config.get("corpus", {}).get("processed_path", "data/processed/papers.jsonl"))
        queries_path = data_config.get("queries_path", "eval/queries/generation_queries.jsonl")
        max_context_papers = int(data_config.get("max_context_papers", 3))
        builder_mode = data_config.get("builder_mode", "weak_supervision")

        if builder_mode == "weak_supervision":
            examples = build_instruction_sft_examples(
                corpus_path=corpus_path,
                max_examples=int(data_config.get("max_examples", 5000)),
                max_compare_pairs=int(data_config.get("max_compare_pairs", 500)),
            )
        else:
            examples = build_grounded_qa_examples(
                corpus_path=corpus_path,
                queries_path=queries_path,
                max_context_papers=max_context_papers,
                generator_config={"grounding": {"max_citations_per_claim": max_context_papers}},
            )
        if not examples:
            raise ValueError("No grounded QA examples were generated.")

        split_idx = max(1, int(0.8 * len(examples)))
        train_examples = examples[:split_idx]
        eval_examples = examples[split_idx:] if split_idx < len(examples) else examples[:1]
        write_grounded_qa_examples(train_path, train_examples)
        write_grounded_qa_examples(eval_path, eval_examples)

    def _run_hf_training(self, train_examples: list[dict], eval_examples: list[dict], output_dir: Path) -> None:
        generation_config = self.config.get("generation", {})
        training_config = self.config.get("training", {})
        tokenizer, model = _load_model_and_tokenizer(generation_config)
        train_dataset = _tokenize_examples(tokenizer, train_examples)
        eval_dataset = _tokenize_examples(tokenizer, eval_examples)
        model = _apply_peft(model, generation_config)
        trainer = _build_trainer(model, tokenizer, train_dataset, eval_dataset, training_config, output_dir)
        trainer.train()
        trainer.save_model(str(output_dir / "generation_adapter"))
        tokenizer.save_pretrained(str(output_dir / "generation_adapter"))
        print(f"Saved generation adapter to {output_dir / 'generation_adapter'}")


def _load_model_and_tokenizer(generation_config: dict) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_name = generation_config["base_model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": generation_config.get("trust_remote_code", False),
    }
    if generation_config.get("use_qlora", False):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=generation_config.get("qlora", {}).get("quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(generation_config.get("qlora", {}).get("use_double_quant", True)),
            bnb_4bit_compute_dtype=getattr(torch, generation_config.get("qlora", {}).get("compute_dtype", "float16")),
        )
        model_kwargs["device_map"] = generation_config.get("device_map", "auto")
        model_kwargs["torch_dtype"] = getattr(torch, generation_config.get("torch_dtype", "float16"))
    else:
        model_kwargs["device_map"] = generation_config.get("device_map", "auto")
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if generation_config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return tokenizer, model


def _apply_peft(model: Any, generation_config: dict) -> Any:
    if not generation_config.get("use_lora", True):
        return model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    lora_config = generation_config.get("lora", {})
    if generation_config.get("use_qlora", False):
        model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=int(lora_config.get("r", 8)),
        lora_alpha=int(lora_config.get("alpha", 16)),
        lora_dropout=float(lora_config.get("dropout", 0.1)),
        target_modules=list(lora_config.get("target_modules", ["q_proj", "v_proj"])),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_config)


def _tokenize_examples(tokenizer: Any, examples: list[dict]) -> Any:
    from datasets import Dataset

    dataset = Dataset.from_list(examples)

    def preprocess(row: dict) -> dict:
        prompt = f"{row['instruction']}\n\nQuestion: {row['question']}\n\nEvidence:\n{row['context']}\n\nAnswer:"
        full_text = f"{prompt} {row['answer']}"
        encoded = tokenizer(full_text, truncation=True, padding="max_length", max_length=1024)
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded

    return dataset.map(preprocess, remove_columns=dataset.column_names)


def _build_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any,
    training_config: dict,
    output_dir: Path,
) -> Any:
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

    training_kwargs = dict(
        output_dir=str(output_dir / "hf_generation"),
        num_train_epochs=float(training_config.get("num_train_epochs", 1)),
        max_steps=int(training_config.get("max_steps", -1)),
        learning_rate=float(training_config.get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(training_config.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(training_config.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 1)),
        logging_steps=int(training_config.get("logging_steps", 10)),
        save_strategy="no",
        fp16=bool(training_config.get("fp16", True)),
        bf16=bool(training_config.get("bf16", False)),
        report_to=[],
    )
    if "evaluation_strategy" in TrainingArguments.__init__.__code__.co_varnames:
        training_kwargs["evaluation_strategy"] = training_config.get("evaluation_strategy", "epoch")
    else:
        training_kwargs["eval_strategy"] = training_config.get("evaluation_strategy", "epoch")
    arguments = TrainingArguments(**training_kwargs)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    return Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
