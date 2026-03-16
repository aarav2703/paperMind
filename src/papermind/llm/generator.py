"""Grounded answer generation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from papermind.llm.grounding import attach_citations, build_context_block, extract_citations
from papermind.llm.prompts import GROUNDED_QA_PROMPT, build_grounded_user_prompt


class GroundedGenerator:
    """Wrapper for local and Hugging Face grounded generation backends."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.provider = config.get("generation", {}).get("provider", "local")
        self._pipeline = None

    def generate(self, question: str, context: list[dict]) -> dict:
        """Return a citation-grounded answer object."""
        if not context:
            return {
                "question": question,
                "answer": "I could not find sufficient supporting evidence in the retrieved papers.",
                "citations": [],
                "context_block": "",
                "provider": self.provider,
            }

        context_block = build_context_block(context)
        citations = [item["paper_id"] for item in context[: self.config.get("grounding", {}).get("max_citations_per_claim", 3)]]

        if self.provider == "huggingface":
            answer = self._generate_with_huggingface(question, context_block, fallback_context=context)
            generated_citations = extract_citations(answer) or citations
        else:
            answer = _compose_grounded_answer(question, context)
            generated_citations = citations

        return {
            "question": question,
            "answer": answer,
            "citations": generated_citations,
            "context_block": context_block,
            "provider": self.provider,
        }

    def _generate_with_huggingface(self, question: str, context_block: str, fallback_context: list[dict]) -> str:
        pipe = self._load_pipeline()
        if pipe is None:
            return _compose_grounded_answer(question, fallback_context)

        user_prompt = build_grounded_user_prompt(question, context_block)
        prompt = f"{GROUNDED_QA_PROMPT}\n\n{user_prompt}"
        generation_config = self.config.get("generation", {})
        outputs = pipe(
            prompt,
            max_new_tokens=int(generation_config.get("max_new_tokens", 256)),
            temperature=float(generation_config.get("temperature", 0.1)),
            do_sample=float(generation_config.get("temperature", 0.1)) > 0.0,
        )
        if not outputs:
            return _compose_grounded_answer(question, fallback_context)
        text = outputs[0].get("generated_text", prompt)
        answer = text[len(prompt) :].strip() if text.startswith(prompt) else text.strip()
        return answer or _compose_grounded_answer(question, fallback_context)

    def _load_pipeline(self) -> Any | None:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except Exception:
            return None

        generation_config = self.config.get("generation", {})
        model_name = generation_config.get("model_name")
        adapter_path = generation_config.get("adapter_path")
        local_files_only = bool(generation_config.get("local_files_only", False))
        if not model_name and not adapter_path:
            return None
        try:
            tokenizer_source = adapter_path if adapter_path and Path(adapter_path).exists() else model_name
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_source or model_name,
                local_files_only=local_files_only,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = None
            if adapter_path and Path(adapter_path).exists() and model_name:
                try:
                    from peft import AutoPeftModelForCausalLM

                    model = AutoPeftModelForCausalLM.from_pretrained(
                        adapter_path,
                        device_map=generation_config.get("device_map", "auto"),
                        torch_dtype=getattr(torch, generation_config.get("torch_dtype", "float16")),
                    )
                except Exception:
                    from peft import PeftModel

                    base_model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        device_map=generation_config.get("device_map", "auto"),
                        torch_dtype=getattr(torch, generation_config.get("torch_dtype", "float16")),
                        local_files_only=local_files_only,
                    )
                    model = PeftModel.from_pretrained(base_model, adapter_path)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map=generation_config.get("device_map", "auto"),
                    torch_dtype=getattr(torch, generation_config.get("torch_dtype", "float16")),
                    local_files_only=local_files_only,
                )

            self._pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)
        except Exception:
            return None
        return self._pipeline


def _compose_grounded_answer(question: str, context: list[dict]) -> str:
    lower_question = question.lower()
    top_items = context[: min(3, len(context))]

    if "compare" in lower_question and len(top_items) >= 2:
        first, second = top_items[0], top_items[1]
        first_summary = _summary_clause(first)
        second_summary = _summary_clause(second)
        return (
            f"{first_summary} {attach_citations('', [first['paper_id']]).strip()} "
            f"In contrast, {second_summary.lower()} {attach_citations('', [second['paper_id']]).strip()}"
        ).strip()

    sentences: list[str] = []
    for item in top_items:
        summary = _summary_clause(item)
        sentences.append(attach_citations(summary, [item["paper_id"]]))
    return " ".join(sentences)


def _summary_clause(item: dict) -> str:
    title = item.get("title", "This paper")
    abstract = item.get("abstract", "").strip()
    if abstract:
        return f"{title} reports that {abstract[0].lower() + abstract[1:] if len(abstract) > 1 else abstract.lower()}"
    return f"{title} is retrieved as relevant evidence"
