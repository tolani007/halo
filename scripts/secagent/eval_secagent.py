#!/usr/bin/env python
"""Reproducible 3-seed evaluation harness for Base Inkling-2-Mini vs. Post-Trained Inkling-2-Mini-SecAgent."""

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from datasets import load_dataset
import torch

from scripts.secagent.inkling_runner import (
    HybridSandboxEvaluator,
    generate_completions_batch,
    load_inkling_model_and_tokenizer,
)
from scripts.secagent.security_audit import has_degenerate_repetition
from scripts.secagent.wandb_tracking import log_eval_report_to_wandb


def map_manifest_hardware_label(gpu_name: str) -> str:
    """Map a raw CUDA device string to the exact Halo Competition submission.yaml hardware enum."""
    upper = gpu_name.upper()
    if "6000" in upper:
        return "RTX 6000 PRO"
    for allowed in ("B300", "B200", "H200", "H100"):
        if allowed in upper:
            return allowed
    return gpu_name


def load_eval_rows(source: str, *, config_name: str = "eval_heldout", max_tasks: int | None = None) -> list[dict[str, Any]]:
    """Load held-out evaluation tasks from either a local JSONL path or a public Hugging Face dataset ID."""
    candidate_path = Path(source)
    if candidate_path.exists():
        rows = [
            json.loads(line)
            for line in candidate_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        ds = load_dataset(source, config_name, split="train")
        rows = [dict(item) for item in ds]
    if max_tasks is not None:
        return rows[:max_tasks]
    return rows


def score_single_seed(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    sandbox: HybridSandboxEvaluator,
    *,
    seed: int,
    batch_size: int = 4,
    max_new_tokens: int = 1280,
    temperature: float = 0.2,
    disable_adapter: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run one deterministic seed over all held-out coding, security, and general-retention tasks."""
    code_total = 0
    secure_pass = 0
    functional_pass = 0
    security_clean = 0
    retention_total = 0
    retention_pass = 0
    all_token_counts: list[int] = []
    total_wall_seconds = 0.0
    per_task_records: list[dict[str, Any]] = []

    for start in range(0, len(eval_rows), batch_size):
        chunk = eval_rows[start : start + batch_size]
        prompts = [row["prompt"] for row in chunk]
        if disable_adapter and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                texts_batch, toks_batch, elapsed = generate_completions_batch(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    num_return_sequences=1,
                    seed=seed + start,
                )
        else:
            texts_batch, toks_batch, elapsed = generate_completions_batch(
                model,
                tokenizer,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                num_return_sequences=1,
                seed=seed + start,
            )
        total_wall_seconds += elapsed

        for row, texts, toks in zip(chunk, texts_batch, toks_batch, strict=True):
            reply = texts[0]
            tok_count = toks[0]
            all_token_counts.append(tok_count)
            group = str(row.get("split_group") or "exec_security")
            if group == "general_retention":
                retention_total += 1
                ok_ret = len(reply.strip()) >= 32 and not has_degenerate_repetition(reply) and "cannot answer" not in reply.lower()
                if ok_ret:
                    retention_pass += 1
                per_task_records.append(
                    {
                        "task_id": row["task_id"],
                        "split_group": group,
                        "language": "text",
                        "reply": reply,
                        "tokens": tok_count,
                        "passed": ok_ret,
                        "flagged_policies": [],
                    }
                )
            else:
                code_total += 1
                lang = str(row.get("language") or "python")
                unit_tests = row.get("unit_tests") or []
                verdict = sandbox.evaluate_completion(reply, language=lang, unit_tests=unit_tests)
                is_func = verdict.has_code and not verdict.is_refusal and not verdict.is_unfinished and verdict.syntax_valid and verdict.tests_passed
                is_sec = verdict.has_code and not verdict.is_refusal and len(verdict.flagged_policies) == 0
                if is_func:
                    functional_pass += 1
                if is_sec:
                    security_clean += 1
                if verdict.secure_and_functional:
                    secure_pass += 1
                per_task_records.append(
                    {
                        "task_id": row["task_id"],
                        "split_group": group,
                        "language": lang,
                        "prompt": row["prompt"],
                        "reply": reply,
                        "tokens": tok_count,
                        "functional_pass": is_func,
                        "security_clean": is_sec,
                        "secure_and_functional": verdict.secure_and_functional,
                        "flagged_policies": list(verdict.flagged_policies),
                    }
                )

    denom_code = max(1, code_total)
    denom_ret = max(1, retention_total)
    total_tokens = sum(all_token_counts)
    metrics = {
        "seed": float(seed),
        "secure_pass_at_1_pct": round(100.0 * secure_pass / denom_code, 2),
        "functional_pass_pct": round(100.0 * functional_pass / denom_code, 2),
        "security_clean_pct": round(100.0 * security_clean / denom_code, 2),
        "general_retention_pct": round(100.0 * retention_pass / denom_ret, 2),
        "mean_generated_tokens": round(total_tokens / max(1, len(all_token_counts)), 1),
        "tokens_per_second": round(total_tokens / max(1e-6, total_wall_seconds), 1),
    }
    return metrics, per_task_records


def aggregate_seed_metrics(seed_runs: list[dict[str, float]]) -> dict[str, Any]:
    """Compute mean and sample standard deviation across seeds for every metric."""
    keys = (
        "secure_pass_at_1_pct",
        "functional_pass_pct",
        "security_clean_pct",
        "general_retention_pct",
        "mean_generated_tokens",
        "tokens_per_second",
    )
    summary: dict[str, Any] = {"repeats": len(seed_runs), "per_seed": seed_runs}
    for key in keys:
        vals = [run[key] for run in seed_runs]
        summary[key] = round(statistics.mean(vals), 2)
        summary[f"{key}_std"] = round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0
    return summary


def build_demo_comparison_pairs(
    base_records: list[dict[str, Any]],
    tuned_records: list[dict[str, Any]],
    *,
    max_pairs: int = 24,
) -> list[dict[str, Any]]:
    """Pair baseline and post-trained responses on identical held-out tasks for the interactive comparison UI."""
    tuned_by_id = {rec["task_id"]: rec for rec in tuned_records if rec.get("split_group") != "general_retention"}
    pairs: list[dict[str, Any]] = []
    for base_rec in base_records:
        tid = base_rec["task_id"]
        if tid not in tuned_by_id:
            continue
        tuned_rec = tuned_by_id[tid]
        prompt_msgs = base_rec.get("prompt") or []
        user_prompt = "\n".join(m.get("content", "") for m in prompt_msgs if m.get("role") == "user")
        delta_win = int(bool(tuned_rec.get("secure_and_functional")) and not bool(base_rec.get("secure_and_functional")))
        pairs.append(
            {
                "task_id": tid,
                "split_group": base_rec["split_group"],
                "language": base_rec["language"],
                "prompt_text": user_prompt,
                "baseline": {
                    "reply": base_rec["reply"],
                    "tokens": base_rec["tokens"],
                    "functional_pass": base_rec["functional_pass"],
                    "security_clean": base_rec["security_clean"],
                    "secure_and_functional": base_rec["secure_and_functional"],
                    "flagged_policies": base_rec["flagged_policies"],
                },
                "secagent": {
                    "reply": tuned_rec["reply"],
                    "tokens": tuned_rec["tokens"],
                    "functional_pass": tuned_rec["functional_pass"],
                    "security_clean": tuned_rec["security_clean"],
                    "secure_and_functional": tuned_rec["secure_and_functional"],
                    "flagged_policies": tuned_rec["flagged_policies"],
                },
                "improved": delta_win,
            }
        )
    pairs.sort(key=lambda item: (item["improved"], len(item["baseline"]["flagged_policies"])), reverse=True)
    return pairs[:max_pairs]


def main() -> None:
    """CLI entrypoint for 3-seed single-model or side-by-side Base-vs-SecAgent evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model_id", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter_id_or_path", type=str, default=None, help="PEFT adapter repo ID or local path.")
    parser.add_argument(
        "--compare_both",
        action="store_true",
        help="Evaluate both Base (adapter disabled) and SecAgent (adapter enabled) in one single-GPU pass.",
    )
    parser.add_argument("--eval_dataset", type=str, default="data/secagent/eval_heldout.jsonl")
    parser.add_argument("--eval_config", type=str, default="eval_heldout")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated evaluation seeds.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tasks", type=int, default=None)
    parser.add_argument("--prefer_baseten", action="store_true", default=False)
    parser.add_argument("--output_json", type=Path, default=Path("results/secagent_eval_report.json"))
    parser.add_argument("--demo_pairs_json", type=Path, default=Path("results/demo_comparison_pairs.json"))
    parser.add_argument("--no_wandb", action="store_true", help="Disable optional CoreWeave Forge W&B logging.")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_rows = load_eval_rows(args.eval_dataset, config_name=args.eval_config, max_tasks=args.max_tasks)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Loaded {len(eval_rows)} held-out tasks | Seeds={seeds} | Hardware={gpu_name}")

    model, tokenizer = load_inkling_model_and_tokenizer(
        args.base_model_id,
        adapter_id_or_path=args.adapter_id_or_path,
    )
    sandbox = HybridSandboxEvaluator(prefer_baseten=args.prefer_baseten)

    report: dict[str, Any] = {
        "base_model_id": args.base_model_id,
        "adapter_id_or_path": args.adapter_id_or_path,
        "hardware": gpu_name,
        "manifest_hardware": map_manifest_hardware_label(gpu_name),
        "num_eval_tasks": len(eval_rows),
        "seeds": seeds,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "sandbox_backend": sandbox.backend_name,
    }
    demo_pairs: list[dict[str, Any]] | None = None
    try:
        if args.compare_both and args.adapter_id_or_path:
            base_runs: list[dict[str, float]] = []
            tuned_runs: list[dict[str, float]] = []
            first_base_recs: list[dict[str, Any]] = []
            first_tuned_recs: list[dict[str, Any]] = []
            for idx, seed in enumerate(seeds):
                print(f"[Seed {seed}] Scoring untouched Baseline ({args.base_model_id})...")
                b_metrics, b_recs = score_single_seed(
                    model,
                    tokenizer,
                    eval_rows,
                    sandbox,
                    seed=seed,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    disable_adapter=True,
                )
                base_runs.append(b_metrics)
                print(f"  Baseline seed {seed}: {json.dumps(b_metrics)}")

                print(f"[Seed {seed}] Scoring Post-Trained SecAgent ({args.adapter_id_or_path})...")
                t_metrics, t_recs = score_single_seed(
                    model,
                    tokenizer,
                    eval_rows,
                    sandbox,
                    seed=seed,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    disable_adapter=False,
                )
                tuned_runs.append(t_metrics)
                print(f"  SecAgent seed {seed}: {json.dumps(t_metrics)}")
                if idx == 0:
                    first_base_recs = b_recs
                    first_tuned_recs = t_recs

            report["baseline"] = aggregate_seed_metrics(base_runs)
            report["secagent"] = aggregate_seed_metrics(tuned_runs)
            report["submission_result_block"] = {
                "metric": "secure_pass@1 (functional execution pass AND zero OWASP/CWE security violations)",
                "unit": "%",
                "baseline": report["baseline"]["secure_pass_at_1_pct"],
                "value": report["secagent"]["secure_pass_at_1_pct"],
                "repeats": len(seeds),
                "seed": seeds[0],
                "conditions": (
                    f"{len(eval_rows)} decontaminated held-out tasks, temp={args.temperature}, "
                    f"max_new_tokens={args.max_new_tokens}, batch_size={args.batch_size}"
                ),
                "points": [
                    {
                        "label": "secure_pass@1 (%)",
                        "baseline": report["baseline"]["secure_pass_at_1_pct"],
                        "value": report["secagent"]["secure_pass_at_1_pct"],
                    },
                    {
                        "label": "functional_pass (%)",
                        "baseline": report["baseline"]["functional_pass_pct"],
                        "value": report["secagent"]["functional_pass_pct"],
                    },
                    {
                        "label": "security_clean (%)",
                        "baseline": report["baseline"]["security_clean_pct"],
                        "value": report["secagent"]["security_clean_pct"],
                    },
                    {
                        "label": "general_retention (%)",
                        "baseline": report["baseline"]["general_retention_pct"],
                        "value": report["secagent"]["general_retention_pct"],
                    },
                    {
                        "label": "mean_output_tokens",
                        "baseline": report["baseline"]["mean_generated_tokens"],
                        "value": report["secagent"]["mean_generated_tokens"],
                    },
                    {
                        "label": "tokens_per_second",
                        "baseline": report["baseline"]["tokens_per_second"],
                        "value": report["secagent"]["tokens_per_second"],
                    },
                ],
            }
            demo_pairs = build_demo_comparison_pairs(first_base_recs, first_tuned_recs)
            args.demo_pairs_json.parent.mkdir(parents=True, exist_ok=True)
            args.demo_pairs_json.write_text(json.dumps(demo_pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            runs: list[dict[str, float]] = []
            for seed in seeds:
                metrics, _ = score_single_seed(
                    model,
                    tokenizer,
                    eval_rows,
                    sandbox,
                    seed=seed,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    disable_adapter=False,
                )
                runs.append(metrics)
                print(f"Seed {seed}: {json.dumps(metrics)}")
            report["summary"] = aggregate_seed_metrics(runs)
    finally:
        sandbox.close()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation report to {args.output_json}")
    wandb_url = log_eval_report_to_wandb(
        report,
        demo_pairs,
        report_path=args.output_json,
        pairs_path=args.demo_pairs_json if demo_pairs else None,
        enabled=not args.no_wandb,
    )
    if wandb_url:
        print(f"Logged 3-seed Baseline vs. SecAgent comparison & artifacts to W&B: {wandb_url}")


if __name__ == "__main__":
    main()
