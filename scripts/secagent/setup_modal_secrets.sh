#!/usr/bin/env bash
# Interactive, history-safe helper to store SecAgent API keys in Modal Secret `secagent-secrets`.
# Keys are read silently (never echoed to your screen or shell history).
set -euo pipefail

if ! command -v modal >/dev/null 2>&1; then
  echo "Installing Modal CLI on Python 3.12 via uv..."
  uv tool install --python 3.12 modal
fi

echo "=== Configuring Modal Secret 'secagent-secrets' (inputs are hidden) ==="
read -rsp "1. Paste Hugging Face Write Token (hf_...): " HF_VAL && echo ""
read -rsp "2. Paste White Circle API Key (wc-...): " WC_VAL && echo ""
read -rsp "3. Paste Baseten API Key (b10_...): " B10_VAL && echo ""
read -rsp "4. Paste CoreWeave Forge W&B API Key (press Enter to skip): " WANDB_VAL && echo ""
read -rp  "5. Optional White Circle Environment ID (press Enter to skip): " WC_ENV_VAL

ARGS=("HF_TOKEN=${HF_VAL}" "WHITECIRCLE_API_KEY=${WC_VAL}" "BASETEN_API_KEY=${B10_VAL}")
if [ -n "${WANDB_VAL}" ]; then
  ARGS+=("WANDB_API_KEY=${WANDB_VAL}")
fi
if [ -n "${WC_ENV_VAL}" ]; then
  ARGS+=("WHITECIRCLE_ENV_ID=${WC_ENV_VAL}")
fi

modal secret create --force secagent-secrets "${ARGS[@]}"
modal secret create --force secagent-hf-token "HF_TOKEN=${HF_VAL}"
echo "Modal secret 'secagent-secrets' saved! Launch training now with:"
echo "  modal run --detach scripts/secagent/modal_train_job.py --gpu H200"
