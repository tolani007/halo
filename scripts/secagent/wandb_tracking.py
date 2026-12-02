"""Optional Weights & Biases (CoreWeave Forge) experiment tracking for Inkling-2-Mini SecAgent.

Targets https://forge.coreweave.com/wandb/tolaniakinola-turing/halo via API host
https://api.forge.coreweave.com. Automatically acts as a zero-network no-op when
WANDB_API_KEY is unset so air-gapped competition judge reruns work without credentials.
"""

import logging
import os
from pathlib import Path
import statistics
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_WANDB_BASE_URL = "https://api.forge.coreweave.com"
DEFAULT_WANDB_ENTITY = "tolaniakinola-turing"
DEFAULT_WANDB_PROJECT = "halo"
DEFAULT_WANDB_GROUP = "inkling2-mini-secagent"
DEFAULT_WANDB_DASHBOARD_URL = "https://forge.coreweave.com/wandb/tolaniakinola-turing/halo"


def configure_wandb_env() -> dict[str, str]:
    """Populate CoreWeave Forge W&B defaults in ``os.environ`` without clobbering user overrides."""
    base_url = os.environ.get("WANDB_BASE_URL", "").strip() or DEFAULT_WANDB_BASE_URL
    entity = os.environ.get("WANDB_ENTITY", "").strip() or DEFAULT_WANDB_ENTITY
    project = os.environ.get("WANDB_PROJECT", "").strip() or DEFAULT_WANDB_PROJECT
    os.environ["WANDB_BASE_URL"] = base_url
    os.environ["WANDB_ENTITY"] = entity
    os.environ["WANDB_PROJECT"] = project
    return {
        "base_url": base_url,
        "entity": entity,
        "project": project,
        "dashboard_url": f"https://forge.coreweave.com/wandb/{entity}/{project}",
    }


def is_wandb_enabled(*, enabled: bool = True) -> bool:
    """Return True only when tracking is enabled and ``WANDB_API_KEY`` is present."""
    if not enabled:
        return False
    if os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return False
    return bool(os.environ.get("WANDB_API_KEY", "").strip())


def _start_wandb_run(
    *,
    run_name: str,
    job_type: str,
    config: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    enabled: bool = True,
) -> Any | None:
    """Start a CoreWeave Forge W&B run if ``WANDB_API_KEY`` is configured; return None on skip or error."""
    env_cfg = configure_wandb_env()
    if not is_wandb_enabled(enabled=enabled):
        return None
    try:
        import wandb  # noqa: PLC0415

        group = os.environ.get("SECAGENT_WANDB_GROUP", "").strip() or DEFAULT_WANDB_GROUP
        return wandb.init(
            entity=env_cfg["entity"],
            project=env_cfg["project"],
            name=run_name,
            group=group,
            job_type=job_type,
            config=config or {},
            tags=tags or ["halo-competition", "ft-inkling", "inkling-2-mini", "secagent"],
            reinit="create_new",
        )
    except Exception as exc:  # pragma: no cover - defensive guard for transient network issues
        logger.warning("Skipping optional W&B run '%s' due to initialization error: %s", run_name, exc)
        return None


def log_dataset_curation_to_wandb(
    stats: dict[str, Any],
    eval_suite: list[dict[str, Any]],
    *,
    manifest_path: Path | None = None,
    enabled: bool = True,
) -> str | None:
    """Log dataset split counts, decontamination metrics, and a held-out preview table to W&B."""
    run = _start_wandb_run(
        run_name="secagent-01-data-curation",
        job_type="data-curation",
        config={"seed": stats.get("seed", 42)},
        enabled=enabled,
    )
    if run is None:
        return None
    try:
        import wandb  # noqa: PLC0415

        flat_metrics: dict[str, Any] = {
            "data/smpo_train_count": stats["smpo_train_count"],
            "data/smpo_val_count": stats["smpo_val_count"],
            "data/grpo_prompts_count": stats["grpo_prompts_count"],
            "data/eval_count": stats["eval_count"],
            "data/removed_contaminated": stats["removed_contaminated"],
        }
        for key, count in (stats.get("eval_breakdown") or {}).items():
            flat_metrics[f"data/eval_{key}"] = count

        preview_table = wandb.Table(
            columns=["task_id", "split_group", "language", "scenario", "license", "source_dataset", "prompt_preview"]
        )
        for row in eval_suite[:40]:
            prompt_msgs = row.get("prompt") or []
            user_text = "\n".join(m.get("content", "") for m in prompt_msgs if m.get("role") == "user")
            preview_table.add_data(
                str(row.get("task_id", "")),
                str(row.get("split_group", "")),
                str(row.get("language", "")),
                str(row.get("scenario", "")),
                str(row.get("license", "")),
                str(row.get("source_dataset", "")),
                user_text[:400],
            )
        flat_metrics["data/eval_heldout_preview"] = preview_table
        run.log(flat_metrics)
        run.summary.update(
            {
                k: v
                for k, v in flat_metrics.items()
                if isinstance(v, (int, float, str, bool))
            }
        )
        if manifest_path is not None and manifest_path.exists():
            artifact = wandb.Artifact("secagent-dataset-manifest", type="dataset-metadata")
            artifact.add_file(str(manifest_path))
            run.log_artifact(artifact)
        url = getattr(run, "url", None)
        return str(url) if url else None
    except Exception as exc:  # pragma: no cover
        logger.warning("W&B dataset curation logging failed softly: %s", exc)
        return None
    finally:
        run.finish()


def summarize_rollout_records(records: list[dict[str, Any]], *, num_groups: int) -> dict[str, Any]:
    """Aggregate hybrid reward, group spread, sandbox pass rate, and CWE violation frequencies."""
    if not records:
        return {
            "total_completions": 0,
            "num_groups": num_groups,
            "mean_hybrid_reward": 0.0,
            "std_hybrid_reward": 0.0,
            "non_degenerate_group_frac": 0.0,
            "functional_pass_pct": 0.0,
            "security_clean_pct": 0.0,
            "secure_and_functional_pct": 0.0,
            "mean_tokens": 0.0,
            "cwe_counts": {},
        }
    rewards = [float(r["hybrid_reward"]) for r in records]
    by_group: dict[int, list[float]] = {}
    cwe_counts: dict[str, int] = {}
    for rec in records:
        by_group.setdefault(int(rec["group_idx"]), []).append(float(rec["hybrid_reward"]))
        for policy in rec.get("flagged_policies") or ():
            cwe_counts[policy] = cwe_counts.get(policy, 0) + 1

    non_degen = sum(1 for vals in by_group.values() if len(vals) > 1 and (max(vals) - min(vals)) > 1e-6)
    total = len(records)
    return {
        "total_completions": total,
        "num_groups": max(1, num_groups),
        "mean_hybrid_reward": round(statistics.mean(rewards), 4),
        "std_hybrid_reward": round(statistics.stdev(rewards), 4) if total > 1 else 0.0,
        "non_degenerate_group_frac": round(non_degen / max(1, len(by_group)), 4),
        "functional_pass_pct": round(100.0 * sum(1 for r in records if r["functional_pass"]) / total, 2),
        "security_clean_pct": round(100.0 * sum(1 for r in records if r["security_clean"]) / total, 2),
        "secure_and_functional_pct": round(100.0 * sum(1 for r in records if r["secure_and_functional"]) / total, 2),
        "mean_tokens": round(statistics.mean(int(r["tokens"]) for r in records), 1),
        "cwe_counts": dict(sorted(cwe_counts.items(), key=lambda kv: kv[1], reverse=True)),
    }


def log_rollout_scoring_to_wandb(
    records: list[dict[str, Any]],
    *,
    num_groups: int,
    sandbox_backend: str,
    model_name_or_path: str,
    enabled: bool = True,
) -> str | None:
    """Log Stage-2 rollout reward histograms, non-degenerate group fraction, and CWE flag breakdown to W&B."""
    summary = summarize_rollout_records(records, num_groups=num_groups)
    run = _start_wandb_run(
        run_name="secagent-03-rollout-scoring",
        job_type="rollout-scoring",
        config={
            "model_name_or_path": model_name_or_path,
            "sandbox_backend": sandbox_backend,
            "num_groups": num_groups,
        },
        enabled=enabled,
    )
    if run is None:
        return None
    try:
        import wandb  # noqa: PLC0415

        cwe_table = wandb.Table(columns=["cwe_policy", "violation_count", "violation_rate_pct"])
        total = max(1, int(summary["total_completions"]))
        for policy_name, count in summary["cwe_counts"].items():
            cwe_table.add_data(policy_name, count, round(100.0 * count / total, 2))

        sample_table = wandb.Table(
            columns=[
                "task_id",
                "language",
                "tokens",
                "functional_pass",
                "security_clean",
                "whitecircle_score",
                "hybrid_reward",
                "flagged_policies",
                "completion_preview",
            ]
        )
        for rec in records[:48]:
            sample_table.add_data(
                str(rec.get("task_id", "")),
                str(rec.get("language", "")),
                int(rec.get("tokens", 0)),
                bool(rec.get("functional_pass", False)),
                bool(rec.get("security_clean", False)),
                rec.get("whitecircle_score"),
                float(rec.get("hybrid_reward", 0.0)),
                ", ".join(rec.get("flagged_policies") or ()),
                str(rec.get("completion_text", ""))[:600],
            )

        rewards = [float(r["hybrid_reward"]) for r in records]
        payload: dict[str, Any] = {
            "rollouts/mean_hybrid_reward": summary["mean_hybrid_reward"],
            "rollouts/std_hybrid_reward": summary["std_hybrid_reward"],
            "rollouts/non_degenerate_group_frac": summary["non_degenerate_group_frac"],
            "rollouts/functional_pass_pct": summary["functional_pass_pct"],
            "rollouts/security_clean_pct": summary["security_clean_pct"],
            "rollouts/secure_and_functional_pct": summary["secure_and_functional_pct"],
            "rollouts/mean_tokens": summary["mean_tokens"],
            "rollouts/cwe_violation_breakdown": cwe_table,
            "rollouts/sample_trajectories": sample_table,
        }
        if rewards:
            payload["rollouts/reward_histogram"] = wandb.Histogram(rewards)
        run.log(payload)
        for key, val in summary.items():
            if isinstance(val, (int, float, str, bool)):
                run.summary[f"rollouts/{key}"] = val
        url = getattr(run, "url", None)
        return str(url) if url else None
    except Exception as exc:  # pragma: no cover
        logger.warning("W&B rollout scoring logging failed softly: %s", exc)
        return None
    finally:
        run.finish()


def log_lora_composition_to_wandb(
    summary: dict[str, Any],
    *,
    composition_json_path: Path | None = None,
    enabled: bool = True,
) -> str | None:
    """Log lossless Stage-1 + Stage-2 rank-32 PEFT composition parity metrics to W&B."""
    run = _start_wandb_run(
        run_name="secagent-05-lora-composition",
        job_type="lora-composition",
        config=summary,
        enabled=enabled,
    )
    if run is None:
        return None
    try:
        import wandb  # noqa: PLC0415

        metrics = {
            "composition/stage1_r": summary["stage1_r"],
            "composition/stage2_r": summary["stage2_r"],
            "composition/composed_r": summary["composed_r"],
            "composition/composed_alpha": summary["composed_alpha"],
            "composition/size_mb": summary["size_mb"],
            "composition/max_parity_rel_error": summary["max_parity_rel_error"],
        }
        run.log(metrics)
        run.summary.update(metrics)
        if composition_json_path is not None and composition_json_path.exists():
            artifact = wandb.Artifact("secagent-lora-composition", type="adapter-metadata")
            artifact.add_file(str(composition_json_path))
            run.log_artifact(artifact)
        url = getattr(run, "url", None)
        return str(url) if url else None
    except Exception as exc:  # pragma: no cover
        logger.warning("W&B LoRA composition logging failed softly: %s", exc)
        return None
    finally:
        run.finish()


def log_eval_report_to_wandb(
    report: dict[str, Any],
    demo_pairs: list[dict[str, Any]] | None = None,
    *,
    report_path: Path | None = None,
    pairs_path: Path | None = None,
    enabled: bool = True,
) -> str | None:
    """Log the 3-seed Baseline vs. Post-Trained SecAgent evaluation tables, deltas, and artifacts to W&B."""
    run = _start_wandb_run(
        run_name="secagent-06-eval-baseline-vs-posttrained",
        job_type="eval-3seed",
        config={
            "base_model_id": report.get("base_model_id"),
            "adapter_id_or_path": report.get("adapter_id_or_path"),
            "hardware": report.get("hardware"),
            "num_eval_tasks": report.get("num_eval_tasks"),
            "seeds": report.get("seeds"),
            "temperature": report.get("temperature"),
            "max_new_tokens": report.get("max_new_tokens"),
            "sandbox_backend": report.get("sandbox_backend"),
        },
        enabled=enabled,
    )
    if run is None:
        return None
    try:
        import wandb  # noqa: PLC0415

        metric_keys = (
            "secure_pass_at_1_pct",
            "functional_pass_pct",
            "security_clean_pct",
            "general_retention_pct",
            "mean_generated_tokens",
            "tokens_per_second",
        )
        payload: dict[str, Any] = {}
        scalar_summary: dict[str, Any] = {}

        if "baseline" in report and "secagent" in report:
            base_agg = report["baseline"]
            sec_agg = report["secagent"]
            comp_table = wandb.Table(
                columns=["metric", "baseline_mean", "baseline_std", "secagent_mean", "secagent_std", "delta"]
            )
            for key in metric_keys:
                b_val = float(base_agg[key])
                b_std = float(base_agg.get(f"{key}_std", 0.0))
                s_val = float(sec_agg[key])
                s_std = float(sec_agg.get(f"{key}_std", 0.0))
                delta = round(s_val - b_val, 2)
                comp_table.add_data(key, b_val, b_std, s_val, s_std, delta)
                scalar_summary[f"eval/baseline_{key}"] = b_val
                scalar_summary[f"eval/secagent_{key}"] = s_val
                scalar_summary[f"eval/delta_{key}"] = delta
            payload["eval/headline_comparison"] = comp_table

            seed_table = wandb.Table(columns=["variant", "seed", *metric_keys])
            for variant_name, agg in (("baseline", base_agg), ("secagent", sec_agg)):
                for seed_row in agg.get("per_seed") or []:
                    seed_table.add_data(
                        variant_name,
                        int(seed_row["seed"]),
                        *[float(seed_row[k]) for k in metric_keys],
                    )
            payload["eval/per_seed_breakdown"] = seed_table
        elif "summary" in report:
            single_agg = report["summary"]
            for key in metric_keys:
                scalar_summary[f"eval/{key}"] = float(single_agg[key])
                scalar_summary[f"eval/{key}_std"] = float(single_agg.get(f"{key}_std", 0.0))

        if demo_pairs:
            pairs_table = wandb.Table(
                columns=[
                    "task_id",
                    "split_group",
                    "language",
                    "improved",
                    "baseline_secure_pass",
                    "secagent_secure_pass",
                    "baseline_tokens",
                    "secagent_tokens",
                    "baseline_flags",
                    "secagent_flags",
                    "prompt_preview",
                    "baseline_reply",
                    "secagent_reply",
                ]
            )
            for pair in demo_pairs:
                b_side = pair["baseline"]
                s_side = pair["secagent"]
                pairs_table.add_data(
                    str(pair["task_id"]),
                    str(pair["split_group"]),
                    str(pair["language"]),
                    int(pair["improved"]),
                    bool(b_side["secure_and_functional"]),
                    bool(s_side["secure_and_functional"]),
                    int(b_side["tokens"]),
                    int(s_side["tokens"]),
                    ", ".join(b_side.get("flagged_policies") or []),
                    ", ".join(s_side.get("flagged_policies") or []),
                    str(pair["prompt_text"])[:350],
                    str(b_side["reply"])[:1200],
                    str(s_side["reply"])[:1200],
                )
            payload["eval/side_by_side_examples"] = pairs_table

        payload.update(scalar_summary)
        run.log(payload)
        run.summary.update(scalar_summary)

        if (report_path and report_path.exists()) or (pairs_path and pairs_path.exists()):
            artifact = wandb.Artifact("secagent-3seed-evaluation", type="evaluation-results")
            if report_path and report_path.exists():
                artifact.add_file(str(report_path))
            if pairs_path and pairs_path.exists():
                artifact.add_file(str(pairs_path))
            run.log_artifact(artifact)

        url = getattr(run, "url", None)
        return str(url) if url else None
    except Exception as exc:  # pragma: no cover
        logger.warning("W&B evaluation report logging failed softly: %s", exc)
        return None
    finally:
        run.finish()
