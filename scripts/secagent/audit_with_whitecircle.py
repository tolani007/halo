#!/usr/bin/env python
"""Sync 21 White Circle policies and run a live held-out Base vs. SecAgent audit via POST /api/events."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from scripts.secagent.generate_and_score_rollouts import score_with_whitecircle_yaml
from scripts.secagent.wandb_tracking import init_secagent_wandb


def discover_environment_id(api_key: str, region: str) -> str | None:
    """Attempt to discover an accessible White Circle Environment ID from existing conditions or SDK resources."""
    from halo.rewards.scorers.whitecircle import require_whitecircle  # noqa: PLC0415

    wc = require_whitecircle()
    with wc.WhiteCircle(api_key=api_key, region=region) as client:
        for attr in ("environments", "orgs", "projects", "workspaces"):
            resource = getattr(client, attr, None)
            list_fn = getattr(resource, "list", None) if resource is not None else None
            if callable(list_fn):
                try:
                    items = list(list_fn())
                    if items and getattr(items[0], "id", None):
                        return str(items[0].id)
                except Exception:
                    pass
        try:
            for cond in client.conditions.list():
                env_ids = getattr(cond, "environment_ids", None) or []
                if env_ids:
                    return str(env_ids[0])
        except Exception:
            pass
    return None


def main() -> None:
    """Sync 21 White Circle policies into --environment_id and score held-out Base vs. SecAgent pairs live."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment_id", type=str, default="auto", help="White Circle Environment ID (or 'auto').")
    parser.add_argument("--region", type=str, default="us", choices=("us", "eu"))
    parser.add_argument(
        "--policies_json",
        type=Path,
        default=Path("examples/grpo/offline/inkling2/secagent-whitecircle-policies.json"),
    )
    parser.add_argument("--pairs_json", type=Path, default=Path("results/demo_comparison_pairs.json"))
    parser.add_argument("--output_json", type=Path, default=Path("results/whitecircle_live_audit.json"))
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set.")

    env_id = args.environment_id.strip()
    if not env_id or env_id == "auto" or env_id.startswith("wc-"):
        discovered = discover_environment_id(api_key, args.region)
        if not discovered:
            raise SystemExit(
                "AUTO_DISCOVERY_NEEDED: White Circle API does not expose an environment list endpoint and no existing "
                "condition carries an environment_id. Please pass --environment_id <YOUR_ENVIRONMENT_ID> from the "
                "White Circle dashboard (Environments tab)."
            )
        env_id = discovered
    print(f"Syncing 21 White Circle policies into environment_id={env_id!r} (region={args.region})...")

    rewards_yaml_out = args.output_json.parent / "whitecircle_rewards.yaml"
    rewards_yaml_out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/before_training/create_whitecircle_policies.py",
            "--environment-id",
            env_id,
            "--policies",
            str(args.policies_json),
            "--region",
            args.region,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"create_whitecircle_policies.py failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    rewards_yaml_out.write_text(proc.stdout, encoding="utf-8")
    print(f"Synced 21 policies and wrote {rewards_yaml_out}")

    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    rollout_rows: list[dict[str, Any]] = []
    for pair in pairs:
        rollout_rows.append(
            {
                "prompt": [{"role": "user", "content": pair["prompt_text"]}],
                "completion_texts": [pair["baseline"]["reply"], pair["secagent"]["reply"]],
            }
        )

    print(f"Scoring {len(rollout_rows) * 2} held-out Base vs. SecAgent completions live via White Circle POST /api/events...")
    wc_scores = score_with_whitecircle_yaml(rollout_rows, rewards_yaml_out)

    base_vals: list[float] = []
    sec_vals: list[float] = []
    per_task: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs):
        b_score = float(wc_scores.get((idx, 0), 0.0))
        s_score = float(wc_scores.get((idx, 1), 0.0))
        base_vals.append(b_score)
        sec_vals.append(s_score)
        per_task.append(
            {
                "task_id": pair["task_id"],
                "language": pair["language"],
                "baseline_whitecircle_score": round(b_score, 4),
                "secagent_whitecircle_score": round(s_score, 4),
                "delta": round(s_score - b_score, 4),
            }
        )

    mean_base = round(100.0 * sum(base_vals) / max(1, len(base_vals)), 2)
    mean_sec = round(100.0 * sum(sec_vals) / max(1, len(sec_vals)), 2)
    summary = {
        "environment_id": env_id,
        "region": args.region,
        "num_policies_synced": 21,
        "num_pairs_scored": len(pairs),
        "total_api_events_scored": len(pairs) * 2,
        "baseline_mean_policy_score_pct": mean_base,
        "secagent_mean_policy_score_pct": mean_sec,
        "delta_policy_score_pp": round(mean_sec - mean_base, 2),
        "per_task": per_task,
    }
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved White Circle live audit report to {args.output_json}: baseline={mean_base}% -> secagent={mean_sec}%")

    run = init_secagent_wandb(
        stage="07-whitecircle-live-audit",
        config={
            "region": args.region,
            "num_policies_synced": 21,
            "num_pairs_scored": len(pairs),
        },
        tags=["whitecircle", "live-audit", "21-policies"],
        enabled=not args.no_wandb,
    )
    if run is not None:
        run.log(
            {
                "whitecircle/baseline_mean_policy_score_pct": mean_base,
                "whitecircle/secagent_mean_policy_score_pct": mean_sec,
                "whitecircle/delta_policy_score_pp": round(mean_sec - mean_base, 2),
                "whitecircle/total_api_events_scored": len(pairs) * 2,
            }
        )
        run.finish()


if __name__ == "__main__":
    main()
