#!/usr/bin/env bash
# End-to-end 1-GPU post-training and 3-seed evaluation pipeline for Inkling-2-Mini-SecAgent (ft-inkling).
# Runs identically inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Baseten H200) or a Colab H100 runtime.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

SCRATCH_ROOT="${HALO_DATA_ROOT:-/tmp/halo_secagent}"
DATA_DIR="${SECAGENT_DATA_DIR:-$SCRATCH_ROOT/data}"
CKPT_ROOT="${SECAGENT_CKPT_ROOT:-$SCRATCH_ROOT/checkpoints}"
RESULTS_DIR="${SECAGENT_RESULTS_DIR:-$SCRATCH_ROOT/results}"
HUB_USER="${SECAGENT_HUB_USER:-focustiki}"
HUB_DATASET_ID="${SECAGENT_HUB_DATASET_ID:-$HUB_USER/inkling2-secagent-data}"
HUB_MODEL_ID="${SECAGENT_HUB_MODEL_ID:-$HUB_USER/inkling2-mini-secagent-lora}"
MAX_PROMPTS_GRPO="${SECAGENT_GRPO_PROMPTS:-160}"
NUM_GENS_GRPO="${SECAGENT_GRPO_GENS:-6}"

commit_modal_volume() {
  python3 -c "
try:
    import modal
    modal.Volume.from_name('halo-secagent-runs').commit()
    print('[Modal Volume] Committed halo-secagent-runs state.')
except Exception:
    pass
" 2>/dev/null || true
}

# CoreWeave Forge Weights & Biases defaults (https://forge.coreweave.com/wandb/tolaniakinola-turing/halo).
# Note: wandb 0.25.x defaults to api.wandb.ai unless WANDB_BASE_URL is explicitly set to CoreWeave Forge.
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
export WANDB_ENTITY="${WANDB_ENTITY:-tolaniakinola-turing}"
export WANDB_PROJECT="${WANDB_PROJECT:-halo}"
export SECAGENT_WANDB_GROUP="${SECAGENT_WANDB_GROUP:-inkling2-mini-secagent-$(date -u +%Y%m%d-%H%M%S)}"
if [ -n "${WANDB_API_KEY:-}" ]; then
  REPORT_TO="wandb"
  echo "[Preflight] W&B tracking ENABLED -> https://forge.coreweave.com/wandb/${WANDB_ENTITY}/${WANDB_PROJECT} (group: ${SECAGENT_WANDB_GROUP})"
else
  REPORT_TO="none"
  echo "[Preflight] WANDB_API_KEY unset -> running with --report_to=none (air-gapped safe)"
fi

mkdir -p "$DATA_DIR" "$CKPT_ROOT" "$RESULTS_DIR"

GPU_MEM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0)")
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')")
if [ "$GPU_MEM_GB" -gt 0 ] && [ "$GPU_MEM_GB" -lt 90 ]; then
  # 80 GB class (e.g. H100): SMPO forwards [chosen, rejected] together, so 2x2560 keeps peak <75 GiB.
  SMPO_MAX_LEN=2560
  ROLLOUT_BATCH=4
  EVAL_BATCH=12
  echo "[Preflight] Detected ${GPU_NAME} (${GPU_MEM_GB} GiB <90 GiB): SMPO max_length=${SMPO_MAX_LEN}, rollout_batch=${ROLLOUT_BATCH}"
elif [ "$GPU_MEM_GB" -ge 90 ] && [ "$GPU_MEM_GB" -lt 125 ]; then
  # 96 GB class (e.g. RTX PRO 6000 Blackwell 96 GB): 2x3584 peaks ~82 GiB (~13 GiB headroom).
  SMPO_MAX_LEN=3584
  ROLLOUT_BATCH=6
  EVAL_BATCH=16
  echo "[Preflight] Detected ${GPU_NAME} (${GPU_MEM_GB} GiB 96GB-class): SMPO max_length=${SMPO_MAX_LEN}, rollout_batch=${ROLLOUT_BATCH}"
else
  # 141+ GB class (e.g. H200 / B200 / B300): 88+ GiB free VRAM above 52.8 GB model allows wide parallel decode!
  SMPO_MAX_LEN=6144
  ROLLOUT_BATCH=8
  EVAL_BATCH=20
  echo "[Preflight] Detected ${GPU_NAME} (${GPU_MEM_GB} GiB): SMPO max_length=${SMPO_MAX_LEN}, rollout_batch=${ROLLOUT_BATCH}, eval_batch=${EVAL_BATCH}"
fi

echo "=== [1/7] Curating & Decontaminating Open Hugging Face Datasets ==="
if [ ! -f "$DATA_DIR/smpo_train.jsonl" ]; then
  python3 scripts/secagent/build_secagent_datasets.py \
    --output_dir "$DATA_DIR" \
    --seed 42 \
    --hub_dataset_id "$HUB_DATASET_ID"
fi

WC_ARGS=()
if [ -n "${WHITECIRCLE_API_KEY:-}" ] && [ -n "${WHITECIRCLE_ENV_ID:-}" ]; then
  echo "=== [2/7] Syncing 21 White Circle Security/Quality/Conciseness Policies ==="
  WC_REGION_FLAG=()
  if [ -n "${WHITECIRCLE_REGION:-}" ]; then
    WC_REGION_FLAG=(--region "$WHITECIRCLE_REGION")
  fi
  if python3 scripts/before_training/create_whitecircle_policies.py \
      --environment-id "$WHITECIRCLE_ENV_ID" \
      --policies examples/grpo/offline/inkling2/secagent-whitecircle-policies.json \
      "${WC_REGION_FLAG[@]}" > "$DATA_DIR/whitecircle_rewards.yaml.tmp"; then
    mv "$DATA_DIR/whitecircle_rewards.yaml.tmp" "$DATA_DIR/whitecircle_rewards.yaml"
    WC_ARGS=(--whitecircle_rewards_yaml "$DATA_DIR/whitecircle_rewards.yaml")
  elif [ -z "${WHITECIRCLE_REGION:-}" ] && python3 scripts/before_training/create_whitecircle_policies.py \
      --environment-id "$WHITECIRCLE_ENV_ID" \
      --policies examples/grpo/offline/inkling2/secagent-whitecircle-policies.json \
      --region eu > "$DATA_DIR/whitecircle_rewards.yaml.tmp"; then
    mv "$DATA_DIR/whitecircle_rewards.yaml.tmp" "$DATA_DIR/whitecircle_rewards.yaml"
    WC_ARGS=(--whitecircle_rewards_yaml "$DATA_DIR/whitecircle_rewards.yaml")
  else
    rm -f "$DATA_DIR/whitecircle_rewards.yaml.tmp"
    echo "[Warning] White Circle policy sync returned 403/error (verify WHITECIRCLE_ENV_ID is your Environment UUID, not API key); continuing with deterministic 15-policy CWE audit + Baseten Sandbox."
  fi
else
  echo "=== [2/7] WHITECIRCLE_ENV_ID unset: using deterministic 15-policy CWE audit + sandbox execution ==="
fi

echo "=== [3/7] Stage 1: Halo SMPOTrainer (LoRA r=16, alpha=32 on Inkling-2-Mini) ==="
STAGE1_OUT="$CKPT_ROOT/stage1-smpo-lora"
if [ ! -f "$STAGE1_OUT/.secagent_done" ]; then
  RUNTIME_SMPO_YAML="$DATA_DIR/runtime_smpo.yaml"
  python3 -c "
import yaml
cfg = yaml.safe_load(open('examples/preference/inkling2/smpo-inkling2-mini-secagent-lora.yaml'))
cfg['dataset'] = ['$DATA_DIR/smpo_train.jsonl']
cfg['output_dir'] = '$STAGE1_OUT'
cfg['max_length'] = int('$SMPO_MAX_LEN')
cfg['overwrite_output_dir'] = True
cfg['report_to'] = '$REPORT_TO'
open('$RUNTIME_SMPO_YAML', 'w').write(yaml.safe_dump(cfg, sort_keys=False))
"
  python3 scripts/training/preference/smpo.py "$RUNTIME_SMPO_YAML"
  touch "$STAGE1_OUT/.secagent_done"
  commit_modal_volume
else
  echo "Stage 1 already completed ($STAGE1_OUT/.secagent_done present); skipping."
fi

if [ -f "$STAGE1_OUT/adapter_model.safetensors" ]; then
  STAGE1_ADAPTER="$STAGE1_OUT"
else
  STAGE1_ADAPTER=$(ls -d "$STAGE1_OUT"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || echo "$STAGE1_OUT")
fi
echo "Stage-1 adapter checkpoint: $STAGE1_ADAPTER"

FINAL_ADAPTER="$CKPT_ROOT/inkling2-mini-secagent-lora"
if [ ! -f "$FINAL_ADAPTER/adapter_model.safetensors" ]; then
  echo "=== [4/7] Merging Stage-1 Adapter onto Scratch Disk (W1 Anchor for Stage-2 KL) ==="
  STAGE1_MERGED="$CKPT_ROOT/stage1-merged"
  if [ ! -f "$STAGE1_MERGED/.secagent_done" ]; then
    python3 scripts/after_training/merge_peft_adapters.py \
      --adapter_dir "$STAGE1_ADAPTER" \
      --output_dir "$STAGE1_MERGED" \
      --dtype bfloat16 \
      --device_map auto
    touch "$STAGE1_MERGED/.secagent_done"
    commit_modal_volume
  fi

  echo "=== [5/7] Sampling K=${NUM_GENS_GRPO} Rollouts & Scoring via Baseten Sandboxes + White Circle ==="
  SCORED_GRPO="$DATA_DIR/offline_grpo_scored.jsonl"
  if [ ! -f "$SCORED_GRPO" ]; then
    python3 scripts/secagent/generate_and_score_rollouts.py \
      --model_name_or_path "$STAGE1_MERGED" \
      --prompts_jsonl "$DATA_DIR/grpo_prompts.jsonl" \
      --output_jsonl "$SCORED_GRPO" \
      --num_generations "$NUM_GENS_GRPO" \
      --batch_size "$ROLLOUT_BATCH" \
      --max_prompts "$MAX_PROMPTS_GRPO" \
      --max_new_tokens 1024 \
      --seed 42 \
      "${WC_ARGS[@]}"
    commit_modal_volume
  else
    echo "Scored rollouts already exist at $SCORED_GRPO; reusing."
  fi

  echo "=== [6/7] Stage 2: Halo OfflineGRPOTrainer (dapo, kl_beta=0.02, chunked logprobs) ==="
  STAGE2_OUT="$CKPT_ROOT/stage2-grpo-lora"
  if [ ! -f "$STAGE2_OUT/.secagent_done" ]; then
    RUNTIME_GRPO_YAML="$DATA_DIR/runtime_offline_grpo.yaml"
    python3 -c "
import yaml
cfg = yaml.safe_load(open('examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-secagent-lora.yaml'))
cfg['model_name_or_path'] = '$STAGE1_MERGED'
cfg['dataset'] = ['$SCORED_GRPO']
cfg['output_dir'] = '$STAGE2_OUT'
cfg['overwrite_output_dir'] = True
cfg['report_to'] = '$REPORT_TO'
open('$RUNTIME_GRPO_YAML', 'w').write(yaml.safe_dump(cfg, sort_keys=False))
"
    python3 scripts/training/grpo/offline.py "$RUNTIME_GRPO_YAML"
    touch "$STAGE2_OUT/.secagent_done"
  fi

  if [ -f "$STAGE2_OUT/adapter_model.safetensors" ]; then
    STAGE2_ADAPTER="$STAGE2_OUT"
  else
    STAGE2_ADAPTER=$(ls -d "$STAGE2_OUT"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || echo "$STAGE2_OUT")
  fi
  python3 scripts/secagent/compose_lora_stages.py \
    --stage1_dir "$STAGE1_ADAPTER" \
    --stage2_dir "$STAGE2_ADAPTER" \
    --output_dir "$FINAL_ADAPTER" \
    --base_model_id "thinkingmachines/Inkling-2-Mini" \
    --hub_model_id "$HUB_MODEL_ID"

  # Free the ~53 GB temporary Stage-1 merged checkpoint now that Stage 1 + Stage 2 are composed over base.
  rm -rf "$STAGE1_MERGED"
  commit_modal_volume
else
  echo "Composed rank-32 adapter already exists at $FINAL_ADAPTER; skipping Stages 4-6."
fi

echo "=== [7/7] 3-Seed Reproducible Evaluation (Base Inkling-2-Mini vs. Post-Trained SecAgent) ==="
python3 scripts/secagent/eval_secagent.py \
  --base_model_id "thinkingmachines/Inkling-2-Mini" \
  --adapter_id_or_path "$FINAL_ADAPTER" \
  --compare_both \
  --eval_dataset "$DATA_DIR/eval_heldout.jsonl" \
  --seeds "42,43,44" \
  --batch_size "$EVAL_BATCH" \
  --max_new_tokens 768 \
  --prefer_baseten \
  --output_json "$RESULTS_DIR/secagent_eval_report.json" \
  --demo_pairs_json "$RESULTS_DIR/demo_comparison_pairs.json"
commit_modal_volume

python3 -c "
import os
from huggingface_hub import HfApi
tok = os.environ.get('HF_TOKEN', '').strip()
if tok:
    try:
        api = HfApi(token=tok)
        api.create_repo(repo_id='$HUB_MODEL_ID', repo_type='model', private=True, exist_ok=True)
        for fname in ('secagent_eval_report.json', 'demo_comparison_pairs.json'):
            api.upload_file(
                path_or_fileobj='$RESULTS_DIR/' + fname,
                path_in_repo='eval_artifacts/' + fname,
                repo_id='$HUB_MODEL_ID',
                repo_type='model',
            )
        print('Uploaded 3-seed evaluation artifacts to https://huggingface.co/$HUB_MODEL_ID')
    except Exception as exc:
        print(f'[Warning] Optional Hub upload of eval_artifacts skipped ({exc}); local files are in $RESULTS_DIR')
else:
    print('HF_TOKEN unset; local 3-seed evaluation artifacts saved in $RESULTS_DIR')
"
echo "Pipeline finished cleanly."
