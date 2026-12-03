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
    "SECAGENT_HUB_USER": "tolani007",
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
        )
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
def run_on_h200(hub_user: str = "tolani007", grpo_prompts: int = 240, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA H200 (141 GB HBM3e, Hopper image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=8 * 3600,
)
def run_on_h100(hub_user: str = "tolani007", grpo_prompts: int = 240, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA H100 (80 GB HBM3, Hopper image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=8 * 3600,
)
def run_on_b200(hub_user: str = "tolani007", grpo_prompts: int = 240, grpo_gens: int = 6) -> dict[str, str]:
    """Run full SecAgent pipeline on 1x NVIDIA B200 (180 GB HBM3e, Blackwell image)."""
    return _execute_pipeline(hub_user=hub_user, grpo_prompts=grpo_prompts, grpo_gens=grpo_gens)


@app.local_entrypoint()
def main(
    gpu: str = "H200",
    hub_user: str = "tolani007",
    grpo_prompts: int = 240,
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
