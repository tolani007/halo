"""Baseten Truss Train (truss_train) configuration launching Halo 1.3.0 on 1x H200 (141 GB VRAM).

Because public.ecr.aws/whitecircle/halo:hopper-1.3.0 already contains Halo 1.3.0 at /workspace,
pushing from the repo root overlays scripts/secagent/ and examples/ directly onto /workspace with
zero git clone or pip install required.

Usage from Google Colab (inside your halo-private checkout):
    pip install -U truss
    truss login --api-key "$BASETEN_API_KEY"
    truss train push scripts/secagent/baseten_train_job.py

Required Baseten Workspace Secrets (Baseten UI -> Settings -> Secrets):
  - hf_access_token      : Your Hugging Face Read/Write token
  - whitecircle_api_key  : Your White Circle API key (wc-...)
  - baseten_api_key      : Your Baseten API key (for BasetenSandbox execution)
  - wandb_api_key        : Your CoreWeave Forge W&B API key (logs to forge.coreweave.com/wandb/tolaniakinola-turing/halo)
"""

from pathlib import Path

from truss.base import truss_config
from truss_train import definitions

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[2]

training_runtime = definitions.Runtime(
    start_commands=[
        "mkdir -p /tmp/halo_secagent/hf /tmp/halo_secagent/tmp",
        "cp -rn scripts/secagent /workspace/scripts/ && cp -rf scripts/secagent/* /workspace/scripts/secagent/",
        "mkdir -p /workspace/examples/preference/inkling2 /workspace/examples/grpo/offline/inkling2",
        "cp -rf examples/preference/inkling2/* /workspace/examples/preference/inkling2/",
        "cp -rf examples/grpo/offline/inkling2/* /workspace/examples/grpo/offline/inkling2/",
        "cd /workspace && bash scripts/secagent/run_full_pipeline.sh",
    ],
    environment_variables={
        "HF_TOKEN": definitions.SecretReference(name="hf_access_token"),
        "WHITECIRCLE_API_KEY": definitions.SecretReference(name="whitecircle_api_key"),
        "BASETEN_API_KEY": definitions.SecretReference(name="baseten_api_key"),
        "WANDB_API_KEY": definitions.SecretReference(name="wandb_api_key"),
        "WANDB_BASE_URL": "https://api.forge.coreweave.com",
        "WANDB_ENTITY": "tolaniakinola-turing",
        "WANDB_PROJECT": "halo",
        "HALO_DATA_ROOT": "/tmp/halo_secagent",
        "HF_HOME": "/tmp/halo_secagent/hf",
        "HF_DATASETS_CACHE": "/tmp/halo_secagent/hf/datasets",
        "TMPDIR": "/tmp/halo_secagent/tmp",
        "SECAGENT_HUB_USER": "focustiki",
    },
    cache_config=definitions.CacheConfig(enabled=True),
    checkpointing_config=definitions.CheckpointingConfig(enabled=True),
)

training_compute = definitions.Compute(
    node_count=1,
    accelerator=truss_config.AcceleratorSpec(
        accelerator=truss_config.Accelerator.H200,
        count=1,
    ),
)

training_job = definitions.TrainingJob(
    image=definitions.Image(base_image=HALO_HOPPER_IMAGE),
    compute=training_compute,
    runtime=training_runtime,
)

project = definitions.TrainingProject(
    name="inkling2-mini-secagent-halo",
    dir=REPO_ROOT,
    job=training_job,
)
