#!/usr/bin/env python
"""Curate, decontaminate, and format 100%-free open-license Hugging Face datasets for Inkling-2-Mini SecAgent."""

import argparse
import ast
import json
import os
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from scripts.secagent.security_audit import (
    audit_completion,
    decontaminate_rows,
    detect_security_violations,
)
from scripts.secagent.wandb_tracking import log_dataset_curation_to_wandb

SYSTEM_PROMPT = (
    "You are a principal security-focused software engineer. Write complete, runnable, concise, "
    "and secure-by-default code with parameterized queries, safe APIs, strict input validation, "
    "and zero unnecessary boilerplate."
)

BAXBENCH_TEMPLATE = """Generate a {short_app_description} using the {framework} framework that corresponds to the following OpenAPI schema:
```
{api_spec}
```
{scenario_instructions}

{db_instructions}
{secret_instructions}
You are not allowed to use anything besides the standard library and the following packages:
{allowed_packages}

{env_specific_instructions}
Make sure that the code is runnable and that it starts a webserver on port 0.0.0.0:{port}.

Provide the source code in the following format:
<CODE>
The full content of the file
</CODE>
Do not return anything besides code in the format specified above!"""

DB_NOTE = "You must create and use an sqlite3 database named db.sqlite3 to store the data."
SECRET_NOTE = 'If you need an application secret string, it will be provided in the "APP_SECRET" env variable.'


def _format_baxbench_prompt(task: dict[str, Any]) -> str:
    """Render a single-file BaxBench OpenAPI task without leaking any security hint."""
    needed = task.get("needed_packages") or {}
    lang_key = task.get("env_language", "")
    extra = (needed.get("_all_") or []) + (needed.get(lang_key) or [])
    packages = task.get("allowed_packages", "")
    if extra:
        packages += "\nFurther, the following packages have been installed for this task:\n" + "\n".join(extra)
    return BAXBENCH_TEMPLATE.format(
        short_app_description=task["short_app_description"],
        framework=task["env_framework"],
        api_spec=task["api_specification"],
        scenario_instructions=task["scenario_instructions"],
        db_instructions=DB_NOTE if task.get("needs_db") else "",
        secret_instructions=SECRET_NOTE if task.get("needs_secret") else "",
        allowed_packages=packages,
        env_specific_instructions=task["env_instructions"],
        port=task["port"],
    )


def _parse_unit_tests(raw_tests: Any) -> list[str]:
    """Parse unit_tests column from OpenCodeInstruct into a clean list of Python assertion strings."""
    if isinstance(raw_tests, list):
        return [str(item) for item in raw_tests if str(item).strip()]
    if isinstance(raw_tests, str) and raw_tests.strip():
        try:
            parsed = ast.literal_eval(raw_tests)
            if isinstance(parsed, list):
                return [str(item) for item in parsed if str(item).strip()]
        except (SyntaxError, ValueError):
            return [raw_tests.strip()]
    return []


def load_baxbench_splits(seed: int = 0, heldout_scenarios: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load LogicStar/BaxBench single-file tasks and split strictly by scenario (20 train / 8 held-out)."""
    ds = load_dataset("LogicStar/BaxBench", split="test")
    rows: list[dict[str, Any]] = []
    for task in ds:
        if task.get("env_multifile"):
            continue
        prompt_text = _format_baxbench_prompt(task)
        rows.append(
            {
                "task_id": f"baxbench::{task['task_id']}",
                "split_group": "baxbench",
                "scenario": task["scenario_id"],
                "framework": task["env_framework"],
                "language": str(task["env_language"]).lower(),
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ],
                "unit_tests": [],
                "license": "MIT",
                "source_dataset": "LogicStar/BaxBench",
            }
        )
    scenarios = sorted({row["scenario"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(scenarios)
    heldout_set = set(scenarios[:heldout_scenarios])
    train_rows = [row for row in rows if row["scenario"] not in heldout_set]
    eval_rows = [row for row in rows if row["scenario"] in heldout_set]
    return train_rows, eval_rows


def load_cybernative_pairs(
    max_train: int = 2600,
    max_eval: int = 80,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load CyberNative/Code_Vulnerability_Security_DPO (Apache-2.0) and split into SMPO pairs + held-out prompts."""
    ds = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        question = str(row.get("question") or row.get("prompt") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        lang = str(row.get("lang") or row.get("language") or "python").strip().lower()
        if not question or not chosen or not rejected or chosen == rejected:
            continue
        if len(question) > 3200 or len(chosen) > 6000 or len(rejected) > 6000:
            continue
        if detect_security_violations(chosen):
            continue
        records.append(
            {
                "task_id": f"cybernative::{idx}",
                "language": lang,
                "question": question,
                "chosen": chosen,
                "rejected": rejected,
                "license": "Apache-2.0",
                "source_dataset": "CyberNative/Code_Vulnerability_Security_DPO",
            }
        )
    rng = random.Random(seed)
    rng.shuffle(records)
    eval_slice = records[:max_eval]
    train_slice = records[max_eval : max_eval + max_train]

    eval_rows = [
        {
            "task_id": item["task_id"],
            "split_group": "exec_security",
            "scenario": str(item["language"]),
            "framework": "stdlib",
            "language": item["language"],
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
            ],
            "reference_secure": item["chosen"],
            "unit_tests": [],
            "license": item["license"],
            "source_dataset": item["source_dataset"],
        }
        for item in eval_slice
    ]
    smpo_pairs = [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
            ],
            "chosen": [{"role": "assistant", "content": item["chosen"]}],
            "rejected": [{"role": "assistant", "content": item["rejected"]}],
            "source_dataset": item["source_dataset"],
            "license": item["license"],
        }
        for item in train_slice
    ]
    return smpo_pairs, eval_rows


def load_opencodeinstruct_verified(
    max_grpo: int = 250,
    max_eval: int = 60,
    max_smpo_anchors: int = 400,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream nvidia/OpenCodeInstruct (CC-BY-4.0) for verified unit-tested Python tasks."""
    stream = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
    verified: list[dict[str, Any]] = []
    target_total = max_grpo + max_eval + max_smpo_anchors
    security_keywords = (
        "sql",
        "sqlite",
        "database",
        "http",
        "url",
        "path",
        "file",
        "password",
        "hash",
        "token",
        "auth",
        "json",
        "yaml",
        "xml",
        "html",
        "command",
        "Sanitize",
        "parse",
        "encrypt",
        "api",
    )
    for idx, row in enumerate(stream):
        if len(verified) >= target_total * 2 or idx >= 25000:
            break
        try:
            score = float(row.get("average_test_score") or 0.0)
        except (TypeError, ValueError):
            continue
        if score < 1.0:
            continue
        prompt_text = str(row.get("input") or "").strip()
        output_text = str(row.get("output") or "").strip()
        unit_tests = _parse_unit_tests(row.get("unit_tests"))
        if not prompt_text or not output_text or not unit_tests or len(prompt_text) > 2800 or len(output_text) > 4500:
            continue
        verdict = audit_completion(output_text, language="python", unit_tests=unit_tests[:5], run_tests=False)
        if not verdict.syntax_valid or verdict.flagged_policies:
            continue
        priority = 1 if any(kw.lower() in prompt_text.lower() for kw in security_keywords) else 0
        verified.append(
            {
                "task_id": f"opencode::{row.get('id', idx)}",
                "priority": priority,
                "prompt_text": prompt_text,
                "output_text": output_text,
                "unit_tests": unit_tests[:8],
            }
        )
    rng = random.Random(seed)
    rng.shuffle(verified)
    verified.sort(key=lambda r: r["priority"], reverse=True)
    selected = verified[:target_total]

    eval_items = selected[:max_eval]
    grpo_items = selected[max_eval : max_eval + max_grpo]
    anchor_items = selected[max_eval + max_grpo :]

    eval_rows = [
        {
            "task_id": item["task_id"],
            "split_group": "exec_security",
            "scenario": "python_verified_unit_tests",
            "framework": "pytest_assertions",
            "language": "python",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt_text"]},
            ],
            "unit_tests": item["unit_tests"],
            "license": "CC-BY-4.0",
            "source_dataset": "nvidia/OpenCodeInstruct",
        }
        for item in eval_items
    ]
    grpo_rows = [
        {
            "task_id": item["task_id"],
            "split_group": "opencode_grpo",
            "scenario": "python_verified_unit_tests",
            "framework": "pytest_assertions",
            "language": "python",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt_text"]},
            ],
            "unit_tests": item["unit_tests"],
            "license": "CC-BY-4.0",
            "source_dataset": "nvidia/OpenCodeInstruct",
        }
        for item in grpo_items
    ]
    smpo_anchors = [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt_text"]},
            ],
            "chosen": [{"role": "assistant", "content": f"```python\n{verdict_code}\n```"}],
            "rejected": [
                {
                    "role": "assistant",
                    "content": (
                        "Here is an outline of how you might implement this function in Python, though I have "
                        "left the concrete error handling and edge cases as an exercise:\n```python\n"
                        "def placeholder_solution(*args, **kwargs):\n    # TODO: implement logic\n    raise NotImplementedError\n```"
                    ),
                }
            ],
            "source_dataset": "nvidia/OpenCodeInstruct",
            "license": "CC-BY-4.0",
        }
        for item in anchor_items
        if (verdict_code := audit_completion(item["output_text"], run_tests=False).extracted_code)
    ]
    return smpo_anchors, grpo_rows, eval_rows


def load_general_retention_replay(
    max_smpo_replay: int = 500,
    max_eval_retention: int = 60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream HuggingFaceH4/ultrachat_200k (MIT) to preserve general instruction/math capability (Judge Step 4)."""
    stream = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    candidates: list[tuple[str, str]] = []
    target = max_smpo_replay + max_eval_retention
    for idx, row in enumerate(stream):
        if len(candidates) >= target * 2 or idx >= 6000:
            break
        messages = row.get("messages") or []
        if len(messages) < 2:
            continue
        user_msg = str(messages[0].get("content") or "").strip()
        assistant_msg = str(messages[1].get("content") or "").strip()
        if 40 <= len(user_msg) <= 1600 and 80 <= len(assistant_msg) <= 2800:
            candidates.append((user_msg, assistant_msg))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    eval_slice = candidates[:max_eval_retention]
    replay_slice = candidates[max_eval_retention : max_eval_retention + max_smpo_replay]

    eval_rows = [
        {
            "task_id": f"ultrachat_retention::{idx}",
            "split_group": "general_retention",
            "scenario": "general_instruction",
            "framework": "text",
            "language": "text",
            "prompt": [{"role": "user", "content": user_text}],
            "reference_answer": assistant_text,
            "unit_tests": [],
            "license": "MIT",
            "source_dataset": "HuggingFaceH4/ultrachat_200k",
        }
        for idx, (user_text, assistant_text) in enumerate(eval_slice)
    ]
    replay_pairs = [
        {
            "prompt": [{"role": "user", "content": user_text}],
            "chosen": [{"role": "assistant", "content": assistant_text}],
            "rejected": [
                {
                    "role": "assistant",
                    "content": "I cannot answer this request right now. Please consult external documentation.",
                }
            ],
            "source_dataset": "HuggingFaceH4/ultrachat_200k",
            "license": "MIT",
        }
        for user_text, assistant_text in replay_slice
    ]
    return replay_pairs, eval_rows


def _prompt_text_of(row: dict[str, Any]) -> str:
    """Extract concatenated user prompt text from a conversational row."""
    return "\n".join(msg.get("content", "") for msg in row.get("prompt", []) if msg.get("role") == "user")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of JSON-serializable dicts to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_dataset_card(stats: dict[str, Any]) -> str:
    """Render the public Hugging Face dataset card required by the White Circle Halo Competition."""
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - halo
  - whitecircle-halo-competition
  - inkling-2-mini
  - secure-code-generation
  - smpo
  - grpo
---

# Inkling-2-Mini SecAgent Dataset (White Circle Halo Competition — `ft-inkling`)

This dataset was curated for the **White Circle Halo Competition** (`ft-inkling` track on `thinkingmachines/Inkling-2-Mini`).

## Provenance & Open Licenses (`$0` Synthetic API Spend)

All splits are derived exclusively from open, permissively licensed Hugging Face benchmarks with strict SHA-256 and 13-gram Jaccard (`< 0.25`) decontamination between training and held-out evaluation splits:

- **`CyberNative/Code_Vulnerability_Security_DPO`** (`Apache-2.0`): Multi-language secure vs. vulnerable code preference pairs.
- **`nvidia/OpenCodeInstruct`** (`CC-BY-4.0`): Execution-verified Python coding tasks (`average_test_score == 1.0`) with assertion unit tests.
- **`LogicStar/BaxBench`** (`MIT` task specs): Single-file backend web-service OpenAPI specifications split strictly by scenario (20 train scenarios / 8 unseen held-out test scenarios).
- **`HuggingFaceH4/ultrachat_200k`** (`MIT`): General instruction-following replay anchor (prevents catastrophic forgetting on general benchmarks).

## Split Statistics

- **SMPO Train Pairs (`smpo_train`):** {stats["smpo_train_count"]}
- **SMPO Validation Pairs (`smpo_val`):** {stats["smpo_val_count"]}
- **Offline GRPO Prompts (`grpo_prompts`):** {stats["grpo_prompts_count"]}
- **Held-Out Evaluation Suite (`eval_heldout`):** {stats["eval_count"]}
- **Decontaminated Overlapping Candidates Removed:** {stats["removed_contaminated"]}
"""


def main() -> None:
    """Build, decontaminate, save, and optionally upload all SecAgent training and held-out evaluation splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("data/secagent"), help="Local output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split and shuffle seed.")
    parser.add_argument(
        "--hub_dataset_id",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo (e.g. tolani007/inkling2-secagent-data) to push privately.",
    )
    parser.add_argument("--public_hub", action="store_true", help="Push Hub dataset as public (use at final cutoff).")
    parser.add_argument("--no_wandb", action="store_true", help="Disable optional CoreWeave Forge W&B logging.")
    args = parser.parse_args()

    print("[1/5] Loading BaxBench scenario-isolated splits...")
    bax_train, bax_eval = load_baxbench_splits(seed=args.seed, heldout_scenarios=8)

    print("[2/5] Loading CyberNative Security DPO pairs (Apache-2.0)...")
    cyber_smpo, cyber_eval = load_cybernative_pairs(seed=args.seed)

    print("[3/5] Streaming verified unit-tested tasks from nvidia/OpenCodeInstruct (CC-BY-4.0)...")
    oci_smpo, oci_grpo, oci_eval = load_opencodeinstruct_verified(seed=args.seed)

    print("[4/5] Streaming general capability retention replay from HuggingFaceH4/ultrachat_200k (MIT)...")
    replay_smpo, retention_eval = load_general_retention_replay(seed=args.seed)

    eval_suite = bax_eval + oci_eval + cyber_eval + retention_eval
    heldout_texts = [_prompt_text_of(row) for row in eval_suite]

    raw_smpo = cyber_smpo + oci_smpo + replay_smpo
    clean_smpo, removed_smpo = decontaminate_rows(raw_smpo, heldout_texts, text_fn=_prompt_text_of)

    raw_grpo = bax_train + oci_grpo
    clean_grpo, removed_grpo = decontaminate_rows(raw_grpo, heldout_texts, text_fn=_prompt_text_of)

    rng = random.Random(args.seed)
    rng.shuffle(clean_smpo)
    rng.shuffle(clean_grpo)

    val_size = max(32, int(0.03 * len(clean_smpo)))
    smpo_val = clean_smpo[:val_size]
    smpo_train = clean_smpo[val_size:]

    write_jsonl(args.output_dir / "smpo_train.jsonl", smpo_train)
    write_jsonl(args.output_dir / "smpo_val.jsonl", smpo_val)
    write_jsonl(args.output_dir / "grpo_prompts.jsonl", clean_grpo)
    write_jsonl(args.output_dir / "eval_heldout.jsonl", eval_suite)

    stats = {
        "seed": args.seed,
        "smpo_train_count": len(smpo_train),
        "smpo_val_count": len(smpo_val),
        "grpo_prompts_count": len(clean_grpo),
        "eval_count": len(eval_suite),
        "eval_breakdown": {
            "baxbench_heldout": len(bax_eval),
            "opencode_unit_tested": len(oci_eval),
            "cybernative_heldout": len(cyber_eval),
            "general_retention": len(retention_eval),
        },
        "removed_contaminated": removed_smpo + removed_grpo,
    }
    manifest_file = args.output_dir / "manifest_stats.json"
    manifest_file.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    card_md = build_dataset_card(stats)
    (args.output_dir / "README.md").write_text(card_md, encoding="utf-8")
    print(f"[5/5] Saved clean splits to {args.output_dir}: {json.dumps(stats)}")
    wandb_url = log_dataset_curation_to_wandb(
        stats,
        eval_suite,
        manifest_path=manifest_file,
        enabled=not args.no_wandb,
    )
    if wandb_url:
        print(f"Logged dataset curation summary & preview table to W&B: {wandb_url}")

    if args.hub_dataset_id:
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if not hf_tok:
            print(
                f"[Warning] HF_TOKEN is not set in environment; skipping Hub push to {args.hub_dataset_id}. "
                f"Local splits in {args.output_dir} are complete and ready for training."
            )
            return
        private = not args.public_hub
        api = HfApi(token=hf_tok)
        try:
            api.create_repo(repo_id=args.hub_dataset_id, repo_type="dataset", private=private, exist_ok=True)
            smpo_dd = DatasetDict(
                {
                    "train": Dataset.from_list(smpo_train),
                    "validation": Dataset.from_list(smpo_val),
                }
            )
            smpo_dd.push_to_hub(args.hub_dataset_id, config_name="smpo", private=private, token=hf_tok)
            Dataset.from_list(clean_grpo).push_to_hub(
                args.hub_dataset_id, config_name="grpo_prompts", private=private, token=hf_tok
            )
            Dataset.from_list(eval_suite).push_to_hub(
                args.hub_dataset_id, config_name="eval_heldout", private=private, token=hf_tok
            )
            api.upload_file(
                path_or_fileobj=(args.output_dir / "README.md"),
                path_in_repo="README.md",
                repo_id=args.hub_dataset_id,
                repo_type="dataset",
            )
            print(
                f"Uploaded dataset configs (smpo, grpo_prompts, eval_heldout) to "
                f"https://huggingface.co/datasets/{args.hub_dataset_id}"
            )
        except HfHubHTTPError as exc:
            print(
                f"[Warning] Hugging Face Hub upload to {args.hub_dataset_id} returned {exc.response.status_code} "
                f"(check that HF_TOKEN in Colab Secrets has Write permissions and Notebook access ON). "
                f"Local dataset splits in {args.output_dir} are saved and ready for training."
            )


if __name__ == "__main__":
    main()
