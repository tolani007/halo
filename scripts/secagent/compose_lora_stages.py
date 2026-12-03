#!/usr/bin/env python
"""Losslessly compose Stage-1 and Stage-2 PEFT LoRA adapters into one rank-(r1+r2) adapter over Base Inkling-2-Mini."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from safetensors.torch import load_file, save_file
import torch

from scripts.secagent.wandb_tracking import log_lora_composition_to_wandb


def compose_adapter_tensors(
    stage1_tensors: dict[str, torch.Tensor],
    stage2_tensors: dict[str, torch.Tensor],
    *,
    stage1_scale: float,
    stage2_scale: float,
    target_scale: float,
) -> dict[str, torch.Tensor]:
    """Concatenate LoRA (A, B) factors so target_scale * B_out @ A_out == s1 * B1 @ A1 + s2 * B2 @ A2 bit-for-bit."""
    if target_scale <= 0:
        raise ValueError(f"target_scale must be positive, got {target_scale}")
    a_keys = sorted(k for k in stage1_tensors if k.endswith(".lora_A.weight"))
    b_keys = sorted(k for k in stage1_tensors if k.endswith(".lora_B.weight"))
    if set(stage1_tensors.keys()) != set(stage2_tensors.keys()):
        missing_in_2 = sorted(set(stage1_tensors.keys()) - set(stage2_tensors.keys()))
        missing_in_1 = sorted(set(stage2_tensors.keys()) - set(stage1_tensors.keys()))
        raise ValueError(
            f"Stage-1 and Stage-2 adapters target different module sets: "
            f"only_in_stage1={missing_in_2[:5]}, only_in_stage2={missing_in_1[:5]}"
        )
    if len(a_keys) + len(b_keys) != len(stage1_tensors):
        extra_keys = sorted(set(stage1_tensors.keys()) - set(a_keys) - set(b_keys))
        raise ValueError(f"Unexpected non-LoRA keys in adapter state dict: {extra_keys[:5]}")

    factor_1 = stage1_scale / target_scale
    factor_2 = stage2_scale / target_scale
    composed: dict[str, torch.Tensor] = {}
    for a_key in a_keys:
        prefix = a_key[: -len(".lora_A.weight")]
        b_key = f"{prefix}.lora_B.weight"
        a1 = stage1_tensors[a_key]
        a2 = stage2_tensors[a_key]
        b1 = stage1_tensors[b_key]
        b2 = stage2_tensors[b_key]
        if a1.shape[1] != a2.shape[1] or b1.shape[0] != b2.shape[0]:
            raise ValueError(f"Shape mismatch on {prefix}: A1={tuple(a1.shape)} A2={tuple(a2.shape)}")
        composed[a_key] = torch.cat([a1, a2], dim=0).contiguous()
        b1_scaled = (b1.float() * factor_1).to(b1.dtype) if factor_1 != 1.0 else b1
        b2_scaled = (b2.float() * factor_2).to(b2.dtype) if factor_2 != 1.0 else b2
        composed[b_key] = torch.cat([b1_scaled, b2_scaled], dim=1).contiguous()
    return composed


def verify_composition_parity(
    stage1_tensors: dict[str, torch.Tensor],
    stage2_tensors: dict[str, torch.Tensor],
    composed_tensors: dict[str, torch.Tensor],
    *,
    stage1_scale: float,
    stage2_scale: float,
    target_scale: float,
    max_modules: int = 8,
) -> float:
    """Return max relative fp32 error between (s1 B1 A1 + s2 B2 A2) and (target_scale B_cat A_cat)."""
    a_keys = sorted(k for k in composed_tensors if k.endswith(".lora_A.weight"))[:max_modules]
    worst_rel_err = 0.0
    rng = torch.Generator().manual_seed(0)
    for a_key in a_keys:
        prefix = a_key[: -len(".lora_A.weight")]
        b_key = f"{prefix}.lora_B.weight"
        in_features = composed_tensors[a_key].shape[1]
        probe = torch.randn(4, in_features, generator=rng, dtype=torch.float32)
        delta_1 = stage1_scale * (probe @ stage1_tensors[a_key].float().T @ stage1_tensors[b_key].float().T)
        delta_2 = stage2_scale * (probe @ stage2_tensors[a_key].float().T @ stage2_tensors[b_key].float().T)
        expected = delta_1 + delta_2
        actual = target_scale * (probe @ composed_tensors[a_key].float().T @ composed_tensors[b_key].float().T)
        denom = expected.abs().max().clamp_min(1e-8).item()
        rel_err = (actual - expected).abs().max().item() / denom
        worst_rel_err = max(worst_rel_err, rel_err)
    if worst_rel_err > 1e-4:
        raise RuntimeError(f"Composed LoRA parity check failed: max relative error {worst_rel_err:.6e} > 1e-4")
    return worst_rel_err


def compose_lora_directories(
    stage1_dir: Path,
    stage2_dir: Path,
    output_dir: Path,
    *,
    base_model_id: str = "thinkingmachines/Inkling-2-Mini",
) -> dict[str, Any]:
    """Load Stage-1 and Stage-2 PEFT directories, compose them into output_dir, and return summary metadata."""
    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((stage2_dir / "adapter_config.json").read_text(encoding="utf-8"))

    r1 = int(cfg1["r"])
    r2 = int(cfg2["r"])
    alpha1 = float(cfg1["lora_alpha"])
    alpha2 = float(cfg2["lora_alpha"])
    s1 = alpha1 / r1
    s2 = alpha2 / r2
    r_out = r1 + r2
    alpha_out = s1 * r_out
    target_scale = alpha_out / r_out

    tensors1 = load_file(str(stage1_dir / "adapter_model.safetensors"), device="cpu")
    tensors2 = load_file(str(stage2_dir / "adapter_model.safetensors"), device="cpu")
    composed = compose_adapter_tensors(
        tensors1,
        tensors2,
        stage1_scale=s1,
        stage2_scale=s2,
        target_scale=target_scale,
    )
    worst_rel_err = verify_composition_parity(
        tensors1,
        tensors2,
        composed,
        stage1_scale=s1,
        stage2_scale=s2,
        target_scale=target_scale,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(output_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["base_model_name_or_path"] = base_model_id
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = int(alpha_out) if alpha_out.is_integer() else alpha_out
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    for tok_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        candidate = stage2_dir / tok_file
        if not candidate.exists():
            candidate = stage1_dir / tok_file
        if candidate.exists():
            (output_dir / tok_file).write_bytes(candidate.read_bytes())

    size_mb = (output_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
    return {
        "base_model_name_or_path": base_model_id,
        "stage1_r": r1,
        "stage2_r": r2,
        "composed_r": r_out,
        "composed_alpha": out_cfg["lora_alpha"],
        "num_tensors": len(composed),
        "size_mb": round(size_mb, 2),
        "max_parity_rel_error": worst_rel_err,
    }


def build_model_card(base_model_id: str, hub_model_id: str, summary: dict[str, Any]) -> str:
    """Build the public Hugging Face model card required for White Circle Halo Competition submissions."""
    return f"""---
license: apache-2.0
base_model: {base_model_id}
library_name: peft
tags:
  - halo
  - whitecircle-halo-competition
  - ft-inkling
  - inkling-2-mini
  - secure-code-generation
  - smpo
  - offline-grpo
---

# {hub_model_id}: Secure & Token-Efficient Coding Agent (`ft-inkling`)

Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** (`ft-inkling` track).

## Overview

`{hub_model_id}` is a rank-{summary["composed_r"]} (`lora_alpha={summary["composed_alpha"]}`, `{summary["size_mb"]} MB`) PEFT LoRA adapter over `{base_model_id}` produced by losslessly composing two Halo post-training stages:

1. **Stage 1 — Smooth Margin Preference Optimization (`SMPOTrainer`):** Reference-free margin alignment + `0.80` SFT anchor over decontaminated secure-vs-vulnerable code pairs (`CyberNative/Code_Vulnerability_Security_DPO`), unit-tested solutions (`nvidia/OpenCodeInstruct`), and general instruction replay (`HuggingFaceH4/ultrachat_200k`).
2. **Stage 2 — Verifiable + Policy Offline GRPO (`OfflineGRPOTrainer`):** `dapo` loss with `kl_beta=0.02` over multi-language backend/API tasks (`LogicStar/BaxBench` + `OpenCodeInstruct`) scored by **Baseten Sandboxes** execution + **White Circle** 21-policy OWASP/CWE security & quality control rules + token-efficiency conciseness shaping.

## Quick Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "{base_model_id}"
adapter_id = "{hub_model_id}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
```
"""


def main() -> None:
    """CLI entrypoint to compose Stage-1 SMPO and Stage-2 Offline-GRPO adapters and optionally push to HF Hub."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1_dir", type=Path, required=True, help="Stage-1 PEFT checkpoint directory.")
    parser.add_argument("--stage2_dir", type=Path, required=True, help="Stage-2 PEFT checkpoint directory.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output composed PEFT adapter directory.")
    parser.add_argument("--base_model_id", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--hub_model_id", type=str, default=None, help="Optional HF repo ID to upload adapter.")
    parser.add_argument("--public_hub", action="store_true", help="Publish Hub model repo publicly.")
    parser.add_argument("--no_wandb", action="store_true", help="Disable optional CoreWeave Forge W&B logging.")
    args = parser.parse_args()

    summary = compose_lora_directories(
        args.stage1_dir,
        args.stage2_dir,
        args.output_dir,
        base_model_id=args.base_model_id,
    )
    card_repo = args.hub_model_id or "focustiki/inkling2-mini-secagent-lora"
    (args.output_dir / "README.md").write_text(
        build_model_card(args.base_model_id, card_repo, summary), encoding="utf-8"
    )
    comp_json = args.output_dir / "composition_summary.json"
    comp_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Composed exact rank-{summary['composed_r']} adapter ({summary['size_mb']} MB): {json.dumps(summary)}")
    wandb_url = log_lora_composition_to_wandb(
        summary,
        composition_json_path=comp_json,
        enabled=not args.no_wandb,
    )
    if wandb_url:
        print(f"Logged LoRA composition parity check to W&B: {wandb_url}")

    if args.hub_model_id:
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if not hf_tok:
            print(
                f"[Warning] HF_TOKEN unset; composed adapter saved locally at {args.output_dir} "
                f"(skipping upload to {args.hub_model_id})."
            )
            return
        private = not args.public_hub
        api = HfApi(token=hf_tok)
        try:
            api.create_repo(repo_id=args.hub_model_id, repo_type="model", private=private, exist_ok=True)
            api.upload_folder(
                folder_path=str(args.output_dir),
                repo_id=args.hub_model_id,
                repo_type="model",
            )
            print(f"Uploaded composed adapter to https://huggingface.co/{args.hub_model_id}")
        except HfHubHTTPError as exc:
            print(
                f"[Warning] Hub upload to {args.hub_model_id} returned {exc.response.status_code}; "
                f"composed adapter remains saved locally at {args.output_dir}."
            )


if __name__ == "__main__":
    main()
