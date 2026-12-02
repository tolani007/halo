# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: baseten, white-circle, lovable
- Team lead: @tolani007
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train `thinkingmachines/Inkling-2-Mini` (`26.4B` looped MoE) into `Inkling-2-Mini-SecAgent` on Halo 1.3.0 to eliminate silent OWASP/CWE vulnerabilities and verbose reasoning bloat in backend and systems code generation without hurting functional correctness or general instruction following. Stage 1 runs Halo's reference-free `SMPOTrainer` (`smooth_lower_bound` margin + `0.80` SFT anchor) on a decontaminated open-license mix of vulnerable-vs-secure code pairs, unit-tested Python tasks, and general instruction replay. Stage 2 samples six trajectories per prompt on single-file backend OpenAPI and security-critical coding tasks, scores each trajectory with Baseten Sandboxes functional execution plus White Circle's 21-policy control layer and a gated conciseness term, and trains `OfflineGRPOTrainer` (`dapo`, `kl_beta=0.02`, `use_chunked_grpo_logprobs=true`), before losslessly composing both stages into a single rank-32 PEFT adapter directly over `thinkingmachines/Inkling-2-Mini`.

## Result

<!-- Populated from results/secagent_eval_report.json once the 3-seed GPU evaluation completes. -->

## How to reproduce

```bash
python3 scripts/secagent/eval_secagent.py --base_model_id thinkingmachines/Inkling-2-Mini --adapter_id_or_path tolani007/inkling2-mini-secagent-lora --eval_dataset tolani007/inkling2-secagent-data --eval_config eval_heldout --seeds 42,43,44
```

Runs on 1 GPU (`RTX 6000 PRO`).

## What it builds on

- `CyberNative/Code_Vulnerability_Security_DPO` (`Apache-2.0`): https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO
- `nvidia/OpenCodeInstruct` (`CC-BY-4.0`): https://huggingface.co/datasets/nvidia/OpenCodeInstruct
- `LogicStar/BaxBench` (`MIT` task specs): https://huggingface.co/datasets/LogicStar/BaxBench
- `HuggingFaceH4/ultrachat_200k` (`MIT`): https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- CoreWeave Forge Weights & Biases experiment tracking: https://forge.coreweave.com/wandb/tolaniakinola-turing/halo

## Limits

- Evaluated on single-file backend services and function/module tasks rather than multi-repository patches.
- Stage-1 and Stage-2 adapters adapt the text tower's attention projections (`q/k/v/relative_position_bias/o_proj.linear`) while routed experts stay frozen in BF16.

## Acknowledgment

- Rules read and accepted by: @tolani007, 2026-12-02
