#!/usr/bin/env python
"""Modal serverless GPU launcher for Inkling-2-Mini-SecAgent (Halo 1.3.0 on 1x H200 / B200 / H100).

Runs White Circle's official prebuilt Halo 1.3.0 container from Amazon ECR Public with a persistent
Modal Volume v2 mounted at /mnt/halo and streams live telemetry to CoreWeave Forge Weights & Biases
(https://forge.coreweave.com/wandb/tolaniakinola-turing/halo).

One-time setup on your Mac:
    uv tool install modal
    modal setup
    bash scripts/secagent/setup_modal_secrets.sh

Launch detached (keeps running in Modal's cloud even if you close your laptop):
    modal run --detach scripts/secagent/modal_train_job.py --gpu H200

Download 3-seed evaluation JSONs once complete:
    modal volume get halo-secagent-runs /secagent/results ./results
"""

from pathlib import Path
import subprocess

import modal

HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE_URI = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-secagent-runs"
SECRET_NAME = "secagent-secrets"
HF_SECRET_NAME = "secagent-hf-token"

COMMON_ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
    "HALO_DATA_ROOT": "/mnt/halo/secagent",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "WANDB_BASE_URL": "https://api.forge.coreweave.com",
    "WANDB_ENTITY": "tolaniakinola-turing",
    "WANDB_PROJECT": "halo",
    "SECAGENT_HUB_USER": "focustiki",
}


def _build_halo_modal_image(registry_uri: str) -> modal.Image:
    """Build a Modal Image from Halo's official ECR image and mount local SecAgent files on client side only."""
    img = (
        modal.Image.from_registry(registry_uri)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(COMMON_ENV)
    )
    if modal.is_local():
        repo_root = Path(__file__).resolve().parents[2]
        img = (
            img.add_local_file(
                str(repo_root / "halo" / "models" / "attention" / "inkling2_relative_flex.py"),
                remote_path="/workspace/halo/models/attention/inkling2_relative_flex.py",
            )
            .add_local_dir(
                str(repo_root / "scripts" / "secagent"),
                remote_path="/workspace/scripts/secagent",
            )
            .add_local_dir(
                str(repo_root / "examples" / "preference" / "inkling2"),
                remote_path="/workspace/examples/preference/inkling2",
            )
            .add_local_dir(
                str(repo_root / "examples" / "grpo" / "offline" / "inkling2"),
                remote_path="/workspace/examples/grpo/offline/inkling2",
            )
            .add_local_dir(
                str(repo_root / "showcase"),
                remote_path="/workspace/showcase",
            )
        )
        traj_archive = repo_root / "trajectories.tar.gz"
        if traj_archive.exists():
            img = img.add_local_file(str(traj_archive), remote_path="/workspace/trajectories.tar.gz")
    return img


app = modal.App("inkling2-mini-secagent-halo")
hopper_image = _build_halo_modal_image(HOPPER_IMAGE_URI)
blackwell_image = _build_halo_modal_image(BLACKWELL_IMAGE_URI)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _execute_pipeline(hub_user: str, grpo_prompts: int, grpo_gens: int) -> dict[str, str]:
    """Run the full 7-step SecAgent post-training and 3-seed evaluation pipeline inside /workspace."""
    import os  # noqa: PLC0415

    for subdir in ("hf/datasets", "tmp", "secagent/data", "secagent/checkpoints", "secagent/results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["SECAGENT_HUB_USER"] = hub_user
    env["SECAGENT_GRPO_PROMPTS"] = str(grpo_prompts)
    env["SECAGENT_GRPO_GENS"] = str(grpo_gens)

    try:
        subprocess.run(
            ["bash", "/workspace/scripts/secagent/run_full_pipeline.sh"],
            cwd="/workspace",
            env=env,
            check=True,
        )
    finally:
        # Always commit Modal Volume v2 so datasets, checkpoints, and results survive interruptions.
        volume.commit()

    report_path = Path("/mnt/halo/secagent/results/secagent_eval_report.json")
    return {
        "status": "completed",
        "eval_report_exists": str(report_path.exists()),
        "eval_report_preview": report_path.read_text(encoding="utf-8")[:2000] if report_path.exists() else "",
    }


@app.function(
    image=hopper_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=8 * 3600,
)
def run_on_h200(hub_user: str = "focustiki", grpo_prompts: int = 160, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA H200 (141 GB HBM3e, Hopper image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=8 * 3600,
)
def run_on_h100(hub_user: str = "focustiki", grpo_prompts: int = 160, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA H100 (80 GB HBM3, Hopper image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=8 * 3600,
)
def run_on_b200(hub_user: str = "focustiki", grpo_prompts: int = 160, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA B200 (180 GB HBM3e, Blackwell image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    timeout=1800,
)
def sync_hub_repos(hub_user: str = "auto", make_public: bool = False, reupload: bool = False) -> dict[str, str]:
    """Upload curated dataset splits, rank-32 LoRA adapter, and 3-seed eval artifacts from Modal Volume to HF Hub."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    from datasets import Dataset, DatasetDict  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(f"HF_TOKEN is empty inside Modal secret {HF_SECRET_NAME!r}.")

    private = not make_public
    api = HfApi(token=token)
    who = api.whoami()
    actual_user = str(who.get("name") or "")
    org_names = {str(org.get("name")) for org in (who.get("orgs") or []) if org.get("name")}
    allowed_namespaces = {actual_user} | org_names
    if not hub_user or hub_user == "auto" or hub_user not in allowed_namespaces:
        resolved_user = actual_user
    else:
        resolved_user = hub_user
    print(f"Authenticated to Hugging Face Hub as {actual_user!r} (target namespace: {resolved_user!r})")

    dataset_repo = f"{resolved_user}/inkling2-secagent-data"
    model_repo = f"{resolved_user}/inkling2-mini-secagent-lora"

    def _set_visibility(repo_id: str, repo_type: str, is_private: bool) -> None:
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=is_private)
        elif hasattr(api, "update_repo_visibility"):
            api.update_repo_visibility(repo_id=repo_id, repo_type=repo_type, private=is_private)

    if make_public and not reupload:
        _set_visibility(dataset_repo, "dataset", False)
        _set_visibility(model_repo, "model", False)
        result_info = {
            "hub_user": resolved_user,
            "dataset_url": f"https://huggingface.co/datasets/{dataset_repo}",
            "model_url": f"https://huggingface.co/{model_repo}",
            "visibility": "public",
        }
        print("SYNC_HUB_RESULT:", json.dumps(result_info))
        return result_info

    data_dir = Path("/mnt/halo/secagent/data")
    adapter_dir = Path("/mnt/halo/secagent/checkpoints/inkling2-mini-secagent-lora")
    results_dir = Path("/mnt/halo/secagent/results")

    def _read_jsonl(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=private, exist_ok=True)
        if make_public:
            _set_visibility(dataset_repo, "dataset", False)
        smpo_dd = DatasetDict(
            {
                "train": Dataset.from_list(_read_jsonl(data_dir / "smpo_train.jsonl")),
                "validation": Dataset.from_list(_read_jsonl(data_dir / "smpo_val.jsonl")),
            }
        )
        smpo_dd.push_to_hub(dataset_repo, config_name="smpo", private=private, token=token)
        Dataset.from_list(_read_jsonl(data_dir / "grpo_prompts.jsonl")).push_to_hub(
            dataset_repo, config_name="grpo_prompts", private=private, token=token
        )
        Dataset.from_list(_read_jsonl(data_dir / "eval_heldout.jsonl")).push_to_hub(
            dataset_repo, config_name="eval_heldout", private=private, token=token
        )
        if (data_dir / "offline_grpo_scored.jsonl").exists():
            Dataset.from_list(_read_jsonl(data_dir / "offline_grpo_scored.jsonl")).push_to_hub(
                dataset_repo, config_name="offline_grpo_scored", private=private, token=token
            )
        if (data_dir / "README.md").exists():
            ds_md = (data_dir / "README.md").read_text(encoding="utf-8").replace(
                "tolani007/inkling2-secagent-data", dataset_repo
            )
            (data_dir / "README.md").write_text(ds_md, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(data_dir / "README.md"),
                path_in_repo="README.md",
                repo_id=dataset_repo,
                repo_type="dataset",
            )

        eval_report_path = results_dir / "secagent_eval_report.json"
        readme_path = adapter_dir / "README.md"
        if readme_path.exists():
            current_md = readme_path.read_text(encoding="utf-8").replace(
                "tolani007/inkling2-mini-secagent-lora", model_repo
            )
            if eval_report_path.exists() and "## 3-Seed Held-Out Evaluation" not in current_md:
                ev = json.loads(eval_report_path.read_text(encoding="utf-8"))
                b = ev.get("baseline", {})
                s = ev.get("secagent", {})
                if b and s:
                    eval_section = (
                        "\n## 3-Seed Held-Out Evaluation (`1x NVIDIA H200`, `280` Decontaminated Tasks, Seeds `42, 43, 44`)\n\n"
                        "| Metric | Baseline (`Inkling-2-Mini`) | Post-Trained (`SecAgent`) |\n"
                        "|---|---:|---:|\n"
                        f"| `secure_pass@1 (%)` | `{b['secure_pass_at_1_pct']}` | `{s['secure_pass_at_1_pct']}` |\n"
                        f"| `functional_pass (%)` | `{b['functional_pass_pct']}` | `{s['functional_pass_pct']}` |\n"
                        f"| `security_clean (%)` | `{b['security_clean_pct']}` | `{s['security_clean_pct']}` |\n"
                        f"| `general_retention (%)` | `{b['general_retention_pct']}` | `{s['general_retention_pct']}` |\n"
                        f"| `mean_output_tokens` | `{b['mean_generated_tokens']}` | `{s['mean_generated_tokens']}` |\n"
                        f"| `tokens_per_second` | `{b['tokens_per_second']}` | `{s['tokens_per_second']}` |\n"
                    )
                    current_md = current_md.rstrip() + "\n" + eval_section
            readme_path.write_text(current_md, encoding="utf-8")
            volume.commit()

        api.create_repo(repo_id=model_repo, repo_type="model", private=private, exist_ok=True)
        if make_public:
            _set_visibility(model_repo, "model", False)
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=model_repo,
            repo_type="model",
        )
        for fname in ("secagent_eval_report.json", "demo_comparison_pairs.json"):
            fpath = results_dir / fname
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"eval_artifacts/{fname}",
                    repo_id=model_repo,
                    repo_type="model",
                )
    except Exception as exc:
        auth_info = who.get("auth", {}).get("accessToken", {})
        raise RuntimeError(
            f"HF Hub sync failed for namespace {resolved_user!r} (whoami={actual_user!r}, "
            f"role={auth_info.get('role')!r}, fineGrained={auth_info.get('fineGrained')}): {exc}"
        ) from None

    result_info = {
        "hub_user": resolved_user,
        "dataset_url": f"https://huggingface.co/datasets/{dataset_repo}",
        "model_url": f"https://huggingface.co/{model_repo}",
        "visibility": "public" if make_public else "private",
    }
    print("SYNC_HUB_RESULT:", json.dumps(result_info))
    return result_info


@app.function(
    image=hopper_image,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    timeout=900,
)
def deploy_hf_space(
    hub_user: str = "auto",
    space_name: str = "inkling2-mini-secagent",
    make_public: bool = False,
) -> dict[str, str]:
    """Deploy the interactive Inkling-2-Mini-SecAgent showcase & writeup to a free Hugging Face Space."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    from huggingface_hub import HfApi  # noqa: PLC0415

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(f"HF_TOKEN is empty inside Modal secret {HF_SECRET_NAME!r}.")

    private = not make_public
    api = HfApi(token=token)
    who = api.whoami()
    actual_user = str(who.get("name") or "")
    org_names = {str(org.get("name")) for org in (who.get("orgs") or []) if org.get("name")}
    resolved_user = actual_user if (not hub_user or hub_user == "auto" or hub_user not in ({actual_user} | org_names)) else hub_user
    repo_id = f"{resolved_user}/{space_name}"
    print(f"Deploying Space {repo_id!r} (canPay={who.get('canPay')}, isPro={who.get('isPro')}, private={private})...")

    sdk_used = "gradio"
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware="zero-a10g",
            private=private,
            exist_ok=True,
        )
    except Exception as exc:
        print(f"ZeroGPU Gradio Space creation returned ({exc}); falling back to free Static Space...")
        sdk_used = "static"
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="static",
            private=private,
            exist_ok=True,
        )

    if make_public:
        api.update_repo_settings(repo_id=repo_id, repo_type="space", private=False)

    with tempfile.TemporaryDirectory(prefix="hf_space_stage_") as stage_dir_str:
        stage_dir = Path(stage_dir_str)
        if sdk_used == "gradio":
            shutil.copy2("/workspace/showcase/hf_space/README.md", stage_dir / "README.md")
            shutil.copy2("/workspace/showcase/hf_space/app.py", stage_dir / "app.py")
            shutil.copy2("/workspace/showcase/lovable_showcase_data.json", stage_dir / "lovable_showcase_data.json")
            shutil.copy2("/workspace/showcase/PUBLIC_WRITEUP.md", stage_dir / "PUBLIC_WRITEUP.md")
            shutil.copy2("/workspace/scripts/secagent/security_audit.py", stage_dir / "security_audit.py")
        else:
            raise RuntimeError(f"Static Space fallback selected for {repo_id!r}; build static bundle.")

        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
        )

    info = {
        "space_id": repo_id,
        "space_url": f"https://huggingface.co/spaces/{repo_id}",
        "sdk": sdk_used,
        "visibility": "public" if make_public else "private",
    }
    print("DEPLOY_SPACE_RESULT:", json.dumps(info))
    return info


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=1800,
)
def run_whitecircle_audit(
    environment_id: str = "6cc743ec-bbe1-4b2e-b808-e7fc34446020",
    region: str = "us",
) -> dict[str, str]:
    """Sync 21 White Circle policies and run live POST /api/events scoring over held-out evaluation pairs."""
    import os  # noqa: PLC0415

    out_path = Path("/mnt/halo/secagent/results/whitecircle_live_audit.json")
    pairs_path = Path("/mnt/halo/secagent/results/demo_comparison_pairs.json")
    proc = subprocess.run(
        [
            "python3",
            "/workspace/scripts/secagent/audit_with_whitecircle.py",
            "--environment_id",
            environment_id,
            "--region",
            region,
            "--pairs_json",
            str(pairs_path),
            "--output_json",
            str(out_path),
        ],
        cwd="/workspace",
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)
    volume.commit()
    return {
        "returncode": str(proc.returncode),
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
        "audit_json": out_path.read_text(encoding="utf-8") if out_path.exists() else "",
    }


@app.function(
    image=hopper_image,
    timeout=600,
)
def scan_trajectories_trufflehog() -> dict[str, str]:
    """Install official TruffleHog binary in an isolated container and scan /workspace/trajectories.tar.gz."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    import tarfile  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    clean_env = dict(os.environ)
    clean_env["TMPDIR"] = "/tmp"
    subprocess.run(
        [
            "bash",
            "-c",
            "curl -sSfL https://raw.githubusercontent.com/trufflesecurity/trufflehog/main/scripts/install.sh "
            "| sh -s -- -b /usr/local/bin",
        ],
        env=clean_env,
        check=True,
    )
    with tempfile.TemporaryDirectory(prefix="thog_scan_", dir="/tmp") as tmp_dir:
        with tarfile.open("/workspace/trajectories.tar.gz", "r:gz") as tar:
            tar.extractall(path=tmp_dir)
        proc = subprocess.run(
            ["/usr/local/bin/trufflehog", "filesystem", tmp_dir, "--no-update", "--json", "--fail"],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
    print("TruffleHog returncode:", proc.returncode)
    if proc.stdout.strip():
        lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        summary = [
            {
                "detector": item.get("DetectorName"),
                "verified": item.get("Verified"),
                "redacted": item.get("Redacted", "")[:12] + "...",
            }
            for item in lines
        ]
        print("TruffleHog findings summary (masked):", summary)
    else:
        summary = []
        print("TruffleHog scan CLEAN: 0 findings!")
    return {"returncode": str(proc.returncode), "num_findings": str(len(summary)), "findings": str(summary)}


@app.local_entrypoint()
def main(
    gpu: str = "H200",
    hub_user: str = "focustiki",
    grpo_prompts: int = 160,
    grpo_gens: int = 6,
) -> None:
    """CLI entrypoint selecting H200 (default, 141 GB), B200 (180 GB), or H100 (80 GB)."""
    choice = gpu.strip().upper()
    dispatch = {
        "H200": run_on_h200,
        "H100": run_on_h100,
        "B200": run_on_b200,
    }
    if choice not in dispatch:
        raise ValueError(f"Unsupported --gpu={gpu!r}; choose one of H200, B200, or H100.")
    print(
        f"Dispatching Inkling-2-Mini-SecAgent pipeline onto Modal 1x {choice} "
        f"(W&B: https://forge.coreweave.com/wandb/tolaniakinola-turing/halo)..."
    )
    result = dispatch[choice].remote(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)
    print("Modal pipeline finished:", result["status"])
    if result.get("eval_report_preview"):
        print(result["eval_report_preview"])
