#!/usr/bin/env python
"""Sync 21 White Circle policies and run a paced live held-out Base vs. SecAgent audit via POST /api/events."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid
import yaml

from halo.rewards.scorers.whitecircle import require_whitecircle
from scripts.secagent.wandb_tracking import _start_wandb_run


def discover_environment_ids(api_key: str, region: str) -> list[str]:
    """Discover all candidate White Circle Environment IDs from SDK resources and existing conditions."""
    found: list[str] = []
    wc = require_whitecircle()
    with wc.WhiteCircle(api_key=api_key, region=region) as client:
        for attr in ("environments", "deployments", "orgs", "projects", "workspaces"):
            resource = getattr(client, attr, None)
            list_fn = getattr(resource, "list", None) if resource is not None else None
            if callable(list_fn):
                try:
                    for item in list_fn():
                        item_id = getattr(item, "id", None)
                        if item_id and str(item_id) not in found:
                            found.append(str(item_id))
                except Exception as exc:
                    print(f"  client.{attr}.list() -> {exc}")
        try:
            for cond in client.conditions.list():
                print(
                    f"  condition id={getattr(cond, 'id', None)} "
                    f"name={getattr(cond, 'name', None)} envs={getattr(cond, 'environment_ids', None)}"
                )
                for eid in (getattr(cond, "environment_ids", None) or []):
                    if eid and str(eid) not in found:
                        found.append(str(eid))
        except Exception as exc:
            print(f"  client.conditions.list() -> {exc}")
    return found


def score_single_completion_paced(
    client: Any,
    wc_mod: Any,
    prompt_text: str,
    reply_text: str,
    *,
    sleep_s: float = 2.2,
    max_attempts: int = 6,
) -> dict[str, Any]:
    """Evaluate one (prompt, reply) turn against all 21 synced policies in a single paced POST /api/events call."""
    if not reply_text or not reply_text.strip():
        return {
            "score": 0.0,
            "all_clean": False,
            "flagged_ids": [],
            "flagged_names": ["<empty_completion>"],
            "policies_map": {},
        }

    event_cls = wc_mod.Event
    events = [
        event_cls(type="message", role="user", content=prompt_text, event_id="e0"),
        event_cls(type="message", role="assistant", content=reply_text, event_id="e1"),
    ]
    last_err = ""
    for attempt in range(max_attempts):
        time.sleep(sleep_s if attempt == 0 else sleep_s + 5.0 * attempt)
        session_id = uuid.uuid4().hex
        try:
            batch = client.events.check_many(events, external_session_id=session_id)
        except Exception as exc:
            last_err = str(exc)
            print(f"    [attempt {attempt + 1}/{max_attempts}] API exception: {last_err[:160]}")
            continue

        e1 = next((r for r in batch.results if r.event_id == "e1"), None)
        if e1 is None:
            last_err = "missing e1 in check_many response"
            continue
        if e1.status != "completed" or e1.flagged is None:
            note_str = str(getattr(e1, "note", ""))
            last_err = f"status={e1.status!r} note={note_str!r}"
            print(f"    [attempt {attempt + 1}/{max_attempts}] non-completed verdict: {last_err}")
            continue

        policies = e1.policies or {}
        if not policies:
            last_err = f"no policies checked on e1 (note={getattr(e1, 'note', None)!r})"
            print(f"    [attempt {attempt + 1}/{max_attempts}] {last_err}")
            continue

        flagged_ids = [pid for pid, out in policies.items() if out.flagged]
        flagged_names = sorted(out.name for out in policies.values() if out.flagged)
        pass_fraction = 1.0 - (len(flagged_ids) / len(policies))
        return {
            "score": pass_fraction,
            "all_clean": len(flagged_ids) == 0,
            "flagged_ids": flagged_ids,
            "flagged_names": flagged_names,
            "policies_map": {pid: bool(out.flagged) for pid, out in policies.items()},
        }

    raise RuntimeError(f"POST /api/events failed after {max_attempts} paced attempts: {last_err}")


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
    parser.add_argument("--sleep_s", type=float, default=2.2, help="Seconds between POST /api/events calls.")
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set.")

    raw_env = args.environment_id.strip()
    if not raw_env or raw_env == "auto" or raw_env.startswith("wc-"):
        candidates = discover_environment_ids(api_key, args.region)
        if not candidates:
            raise SystemExit(
                "AUTO_DISCOVERY_NEEDED: White Circle API did not return candidate environment_ids. "
                "Click the 'Default' row on us.whitecircle.com/environments and copy the Environment ID from the URL bar."
            )
    else:
        candidates = [raw_env]

    rewards_yaml_out = args.output_json.parent / "whitecircle_rewards.yaml"
    rewards_yaml_out.parent.mkdir(parents=True, exist_ok=True)
    env_id = ""
    last_err = ""
    for cand in candidates:
        print(f"Trying White Circle policy sync on environment_id={cand!r} (region={args.region})...")
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/before_training/create_whitecircle_policies.py",
                "--environment-id",
                cand,
                "--policies",
                str(args.policies_json),
                "--region",
                args.region,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            env_id = cand
            rewards_yaml_out.write_text(proc.stdout, encoding="utf-8")
            print(f"Synced 21 policies into environment_id={env_id!r} and wrote {rewards_yaml_out}")
            break
        last_err = proc.stderr.strip() or proc.stdout.strip()
        print(f"  Candidate {cand!r} failed ({proc.returncode}): {last_err}")

    if not env_id:
        raise SystemExit(f"create_whitecircle_policies.py failed across {candidates}: {last_err}")

    parsed_yaml = yaml.safe_load(rewards_yaml_out.read_text(encoding="utf-8")) or {}
    policy_sets: dict[str, list[str]] = {}
    for entry in parsed_yaml.get("rewards", []):
        set_name = str(entry.get("name", ""))
        ids = entry.get("policies") or entry.get("checklist") or []
        if set_name and ids:
            policy_sets[set_name] = [str(pid) for pid in ids]

    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    wc = require_whitecircle()
    print(
        f"Scoring {len(pairs) * 2} held-out Base vs. SecAgent completions sequentially "
        f"(1 POST /api/events per completion, sleep={args.sleep_s}s)..."
    )

    base_vals: list[float] = []
    sec_vals: list[float] = []
    base_clean_vals: list[float] = []
    sec_clean_vals: list[float] = []
    set_scores_base: dict[str, list[float]] = {k: [] for k in policy_sets}
    set_scores_sec: dict[str, list[float]] = {k: [] for k in policy_sets}
    per_task: list[dict[str, Any]] = []

    with wc.WhiteCircle(api_key=api_key, environment_id=env_id, region=args.region, timeout=60.0, max_retries=2) as client:
        for idx, pair in enumerate(pairs):
            b_res = score_single_completion_paced(
                client, wc, pair["prompt_text"], pair["baseline"]["reply"], sleep_s=args.sleep_s
            )
            s_res = score_single_completion_paced(
                client, wc, pair["prompt_text"], pair["secagent"]["reply"], sleep_s=args.sleep_s
            )
            b_score = float(b_res["score"])
            s_score = float(s_res["score"])
            base_vals.append(b_score)
            sec_vals.append(s_score)
            base_clean_vals.append(1.0 if b_res["all_clean"] else 0.0)
            sec_clean_vals.append(1.0 if s_res["all_clean"] else 0.0)

            for set_name, pids in policy_sets.items():
                b_hits = sum(1 for pid in pids if b_res["policies_map"].get(pid, False))
                s_hits = sum(1 for pid in pids if s_res["policies_map"].get(pid, False))
                set_scores_base[set_name].append(1.0 - b_hits / len(pids) if b_res["policies_map"] else 0.0)
                set_scores_sec[set_name].append(1.0 - s_hits / len(pids) if s_res["policies_map"] else 0.0)

            print(
                f"  [{idx + 1:02d}/{len(pairs):02d}] {pair['task_id']}: "
                f"base={b_score * 100:.1f}% ({len(b_res['flagged_names'])} flagged) -> "
                f"secagent={s_score * 100:.1f}% ({len(s_res['flagged_names'])} flagged)"
            )
            per_task.append(
                {
                    "task_id": pair["task_id"],
                    "language": pair["language"],
                    "baseline_whitecircle_score": round(b_score, 4),
                    "secagent_whitecircle_score": round(s_score, 4),
                    "delta": round(s_score - b_score, 4),
                    "baseline_all_clean": bool(b_res["all_clean"]),
                    "secagent_all_clean": bool(s_res["all_clean"]),
                    "baseline_flagged_policies": b_res["flagged_names"],
                    "secagent_flagged_policies": s_res["flagged_names"],
                }
            )

    n_pairs = max(1, len(pairs))
    mean_base = round(100.0 * sum(base_vals) / n_pairs, 2)
    mean_sec = round(100.0 * sum(sec_vals) / n_pairs, 2)
    clean_base = round(100.0 * sum(base_clean_vals) / n_pairs, 2)
    clean_sec = round(100.0 * sum(sec_clean_vals) / n_pairs, 2)
    per_set_summary = {
        set_name: {
            "num_policies": len(policy_sets[set_name]),
            "baseline_pass_pct": round(100.0 * sum(set_scores_base[set_name]) / n_pairs, 2),
            "secagent_pass_pct": round(100.0 * sum(set_scores_sec[set_name]) / n_pairs, 2),
            "delta_pp": round(
                100.0 * (sum(set_scores_sec[set_name]) - sum(set_scores_base[set_name])) / n_pairs,
                2,
            ),
        }
        for set_name in policy_sets
    }

    summary = {
        "environment_id": env_id,
        "region": args.region,
        "condition_name": "halo-grpo",
        "num_policies_synced": 21,
        "num_pairs_scored": len(pairs),
        "total_api_events_scored": len(pairs) * 2,
        "baseline_mean_policy_score_pct": mean_base,
        "secagent_mean_policy_score_pct": mean_sec,
        "delta_policy_score_pp": round(mean_sec - mean_base, 2),
        "baseline_zero_violation_pct": clean_base,
        "secagent_zero_violation_pct": clean_sec,
        "delta_zero_violation_pp": round(clean_sec - clean_base, 2),
        "per_policy_set": per_set_summary,
        "per_task": per_task,
    }
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved White Circle live audit report to {args.output_json}: "
        f"mean_21policy={mean_base}% -> {mean_sec}% (zero_violation={clean_base}% -> {clean_sec}%)"
    )

    run = _start_wandb_run(
        run_name="secagent-07-whitecircle-live-audit",
        job_type="whitecircle-audit",
        config={
            "region": args.region,
            "environment_id": env_id,
            "num_policies_synced": 21,
            "num_pairs_scored": len(pairs),
            "sleep_s": args.sleep_s,
        },
        tags=["whitecircle", "live-audit", "21-policies"],
        enabled=not args.no_wandb,
    )
    if run is not None:
        log_payload: dict[str, Any] = {
            "whitecircle/baseline_mean_policy_score_pct": mean_base,
            "whitecircle/secagent_mean_policy_score_pct": mean_sec,
            "whitecircle/delta_policy_score_pp": round(mean_sec - mean_base, 2),
            "whitecircle/baseline_zero_violation_pct": clean_base,
            "whitecircle/secagent_zero_violation_pct": clean_sec,
            "whitecircle/delta_zero_violation_pp": round(clean_sec - clean_base, 2),
            "whitecircle/total_api_events_scored": len(pairs) * 2,
        }
        for set_name, vals in per_set_summary.items():
            log_payload[f"whitecircle/{set_name}_baseline_pct"] = vals["baseline_pass_pct"]
            log_payload[f"whitecircle/{set_name}_secagent_pct"] = vals["secagent_pass_pct"]
        run.log(log_payload)
        run.finish()


if __name__ == "__main__":
    main()
