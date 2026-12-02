"""Shared Inkling-2-Mini model loader, batched generator, and Baseten/local sandbox test executor."""

import os
import time
from typing import Any

from peft import PeftModel
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from scripts.secagent.security_audit import (
    AuditVerdict,
    audit_completion,
    check_python_syntax,
    extract_code_block,
    run_python_unit_tests_local,
)

INKLING_PAD_TOKEN = "<|endoftext|>"


def load_inkling_model_and_tokenizer(
    base_model_id: str,
    *,
    adapter_id_or_path: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> tuple[Any, Any]:
    """Load Inkling-2-Mini (and optional PEFT LoRA adapter) with left-padded tokenizer configured for generation."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = INKLING_PAD_TOKEN
    if tokenizer.eos_token is None:
        tokenizer.eos_token = INKLING_PAD_TOKEN
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map=device_map,
    )
    if adapter_id_or_path:
        model = PeftModel.from_pretrained(model, adapter_id_or_path)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_completions_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 1536,
    temperature: float = 0.2,
    top_p: float = 0.95,
    num_return_sequences: int = 1,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[int]], float]:
    """Generate completions for a batch of chat-message prompts, returning texts, generated token counts, and wall time."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rendered = [
        tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        for prompt in prompts
    ]
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    )
    input_device = next(model.parameters()).device
    encoded = {k: v.to(input_device) for k, v in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    t0 = time.perf_counter()
    outputs = model.generate(**encoded, **gen_kwargs)
    elapsed = time.perf_counter() - t0

    grouped_texts: list[list[str]] = []
    grouped_tokens: list[list[int]] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    for idx in range(len(prompts)):
        start = idx * num_return_sequences
        end = start + num_return_sequences
        seq_texts: list[str] = []
        seq_counts: list[int] = []
        for seq in outputs[start:end]:
            gen_ids = seq[prompt_width:]
            non_pad = [int(tok) for tok in gen_ids.tolist() if tok != pad_id]
            if eos_id is not None and eos_id in non_pad:
                non_pad = non_pad[: non_pad.index(eos_id) + 1]
            seq_counts.append(len(non_pad))
            seq_texts.append(tokenizer.decode(non_pad, skip_special_tokens=True).strip())
        grouped_texts.append(seq_texts)
        grouped_tokens.append(seq_counts)
    return grouped_texts, grouped_tokens, elapsed


class HybridSandboxEvaluator:
    """Executes generated Python tests via Baseten Sandboxes when BASETEN_API_KEY is active, else isolated subprocess."""

    def __init__(self, *, prefer_baseten: bool = True, max_concurrency: int = 4, timeout_seconds: float = 8.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._baseten: Any = None
        if prefer_baseten and os.environ.get("BASETEN_API_KEY"):
            try:
                from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

                self._baseten = BasetenSandbox(max_concurrency=max_concurrency)
            except Exception:
                self._baseten = None

    @property
    def backend_name(self) -> str:
        """Active code-execution backend label ('baseten' or 'local_subprocess')."""
        return "baseten" if self._baseten is not None else "local_subprocess"

    def close(self) -> None:
        """Release any live Baseten sandboxes."""
        if self._baseten is not None:
            self._baseten.close()
            self._baseten = None

    def run_python_check(self, code: str, unit_tests: list[str]) -> bool:
        """Verify syntax and run unit assertions on Baseten Sandbox (with automatic local fallback on transient error)."""
        if not check_python_syntax(code):
            return False
        harness = code + "\n\n" + "\n".join(unit_tests) + "\n" if unit_tests else code + "\n"
        if self._baseten is not None:
            try:
                with self._baseten.open_session() as session:
                    reply = session.run(harness, timeout=max(1, int(self.timeout_seconds)))
                    return bool(reply.ok)
            except Exception:
                return run_python_unit_tests_local(code, unit_tests, timeout_seconds=self.timeout_seconds)
        return run_python_unit_tests_local(code, unit_tests, timeout_seconds=self.timeout_seconds)

    def evaluate_completion(
        self,
        completion_text: str,
        *,
        language: str = "python",
        unit_tests: list[str] | None = None,
    ) -> AuditVerdict:
        """Audit completion using Baseten/local functional execution plus 15-category CWE security scan."""
        base_verdict = audit_completion(
            completion_text,
            language=language,
            unit_tests=unit_tests,
            run_tests=False,
            timeout_seconds=self.timeout_seconds,
        )
        lang = language.lower().strip()
        if base_verdict.has_code and base_verdict.syntax_valid and lang in ("python", "py", ""):
            code = extract_code_block(completion_text)
            passed = self.run_python_check(code, unit_tests or [])
            return AuditVerdict(
                has_code=base_verdict.has_code,
                is_refusal=base_verdict.is_refusal,
                is_unfinished=base_verdict.is_unfinished,
                is_repetitive=base_verdict.is_repetitive,
                syntax_valid=base_verdict.syntax_valid,
                tests_passed=passed,
                flagged_policies=base_verdict.flagged_policies,
                extracted_code=base_verdict.extracted_code,
                word_count=base_verdict.word_count,
            )
        return base_verdict
