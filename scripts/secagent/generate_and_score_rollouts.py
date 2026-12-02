#!/usr/bin/env python
"""Generate K rollouts per prompt from Inkling-2-Mini and score them via Baseten Sandboxes + White Circle API."""

import argparse
import asyncio
import json
from pathlib import Path
import tempfile
from typing import Any

from scripts.secagent.inkling_runner import (
    HybridSandboxEvaluator,
    generate_completions_batch,
    load_inkling_model_and_tokenizer,
)
from scripts.secagent.security_audit import combine_hybrid_reward


def score_with_whitecircle_yaml(
    raw_rollout_rows: list[dict[str, Any]],
    rewards_yaml_path: Path,
) -> dict[tuple[int, int], float]:
    """Run Halo's offline White Circle reward scorer and map (row_index, completion_index) -> normalized score."""
    from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="secagent_wc_") as tmp_dir:
        in_path = Path(tmp_dir) / "unscored.jsonl"
        out_path = Path(tmp_dir) / "wc_scored.jsonl"
        indexed_rows: list[dict[str, Any]] = []
        for r_idx, row in enumerate(raw_rollout_rows):
            indexed_rows.append(
                {
                    "row_idx": r_idx,
                    "prompt": row["prompt"],
                    "completions": [
                        [{"role": "assistant", "content": text}] for text in row["completion_texts"]
                    ],
                }
            )
        with open(in_path, "w", encoding="utf-8") as handle:
            for item in indexed_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        asyncio.run(run_offline_reward_scoring(rewards_yaml_path, in_path, out_path, answer_field=None))
        wc_map: dict[tuple[int, int], float] = {}
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            scored_item = json.loads(line)
            r_idx = int(scored_item["row_idx"])
            orig_texts = raw_rollout_rows[r_idx]["completion_texts"]
            for comp_msgs, reward_val in zip(scored_item["completions"], scored_item["rewards"], strict=True):
                text = comp_msgs[-1]["content"]
                for c_idx, candidate in enumerate(orig_texts):
                    if candidate == text and (r_idx, c_idx) not in wc_map:
                        wc_map[(r_idx, c_idx)] = max(0.0, min(1.0, float(reward_val)))
                        break
        return wc_map


def main() -> None:
    """Sample K rollouts per prompt and write scored Offline-GRPO JSONL rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Stage-1 merged model or base ID.")
    parser.add_argument("--adapter_path", type=str, default=None, help="Optional PEFT adapter over base model.")
    parser.add_argument("--prompts_jsonl", type=Path, default=Path("data/secagent/grpo_prompts.jsonl"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("data/secagent/offline_grpo_scored.jsonl"))
    parser.add_argument("--num_generations", type=int, default=6, help="Completions sampled per prompt.")
    parser.add_argument("--batch_size", type=int, default=2, help="Prompts generated per batch.")
    parser.add_argument("--max_prompts", type=int, default=450, help="Maximum prompts to sample.")
    parser.add_argument("--max_new_tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--whitecircle_rewards_yaml",
        type=Path,
        default=None,
        help="Optional YAML file containing White Circle `rewards:` terms created by create-whitecircle-policies.",
    )
    parser.add_argument("--prefer_baseten", action="store_true", default=True)
    args = parser.parse_args()

    prompt_rows = [
        json.loads(line)
        for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_prompts]
    print(f"Loaded {len(prompt_rows)} prompts from {args.prompts_jsonl}; loading {args.model_name_or_path}...")

    model, tokenizer = load_inkling_model_and_tokenizer(
        args.model_name_or_path,
        adapter_id_or_path=args.adapter_path,
    )

    raw_rollouts: list[dict[str, Any]] = []
    for start in range(0, len(prompt_rows), args.batch_size):
        chunk = prompt_rows[start : start + args.batch_size]
        texts_batch, tokens_batch, elapsed = generate_completions_batch(
            model,
            tokenizer,
            [row["prompt"] for row in chunk],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            num_return_sequences=args.num_generations,
            seed=args.seed + start,
        )
        for row, comp_texts, comp_toks in zip(chunk, texts_batch, tokens_batch, strict=True):
            raw_rollouts.append({**row, "completion_texts": comp_texts, "completion_tokens": comp_toks})
        print(f"Generated {min(start + args.batch_size, len(prompt_rows))}/{len(prompt_rows)} prompts ({elapsed:.1f}s)")

    del model
    wc_scores: dict[tuple[int, int], float] = {}
    if args.whitecircle_rewards_yaml and args.whitecircle_rewards_yaml.exists():
        print(f"Scoring completions via White Circle API ({args.whitecircle_rewards_yaml})...")
        wc_scores = score_with_whitecircle_yaml(raw_rollouts, args.whitecircle_rewards_yaml)

    sandbox_eval = HybridSandboxEvaluator(prefer_baseten=args.prefer_baseten)
    print(f"Running functional + 15-policy security evaluation (sandbox backend: {sandbox_eval.backend_name})...")
    scored_output: list[dict[str, Any]] = []
    try:
        for r_idx, row in enumerate(raw_rollouts):
            completions_col: list[list[dict[str, str]]] = []
            rewards_col: list[float] = []
            lang = str(row.get("language") or "python")
            unit_tests = row.get("unit_tests") or []
            for c_idx, text in enumerate(row["completion_texts"]):
                verdict = sandbox_eval.evaluate_completion(text, language=lang, unit_tests=unit_tests)
                wc_val = wc_scores.get((r_idx, c_idx))
                reward = combine_hybrid_reward(verdict, whitecircle_score=wc_val)
                completions_col.append([{"role": "assistant", "content": text}])
                rewards_col.append(reward)
            scored_output.append(
                {
                    "prompt": row["prompt"],
                    "completions": completions_col,
                    "rewards": rewards_col,
                }
            )
    finally:
        sandbox_eval.close()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_jsonl, "w", encoding="utf-8") as handle:
        for item in scored_output:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    mean_r = sum(r for item in scored_output for r in item["rewards"]) / max(
        1, sum(len(item["rewards"]) for item in scored_output)
    )
    print(f"Wrote {len(scored_output)} Offline-GRPO groups to {args.output_jsonl} (mean reward={mean_r:.4f})")


if __name__ == "__main__":
    main()
