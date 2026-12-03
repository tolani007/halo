# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, white-circle, lovable
- Team lead: @tolani007
- Branch of the public fork that holds the final code: work

## What changed and why

Untouched `thinkingmachines/Inkling-2-Mini` often emits unsafe APIs or uses its `768`-token limit on planning text before finishing runnable code. We post-trained `thinkingmachines/Inkling-2-Mini` on Halo 1.3.0 in two stages and composed them into one rank-32 PEFT adapter of `29.47` MB (`max` relative parity error `2.67e-7`). Stage 1 ran Halo's reference-free `SMPOTrainer` at `r=16` and `alpha=32` for `192` steps on decontaminated vulnerable-versus-secure code pairs, unit-tested Python tasks, and instruction replay. Stage 2 sampled `960` on-policy trajectories on backend OpenAPI and security prompts and scored them with Baseten Sandboxes execution plus OWASP/CWE security policies. It then trained `OfflineGRPOTrainer` with `dapo` and `kl_beta=0.02` at `r=16` and `alpha=32` for `70` steps.

## Result

`secure_pass@1`, requiring functional execution pass and zero OWASP/CWE violations, rose from `53.18%` on `thinkingmachines/Inkling-2-Mini` to `70.3%` on `Inkling-2-Mini-SecAgent`. Both models ran in one job across `3` repeats with seeds `42`, `43`, and `44` on `280` decontaminated held-out tasks (`220` code and `60` general retention). Each evaluation pass ran on `1` `H200` GPU at `temperature=0.2`, `max_new_tokens=768`, and `batch_size=20`, taking `198` minutes total.

| Metric | Baseline (`Inkling-2-Mini`) | Post-Trained (`SecAgent`) |
|---|---:|---:|
| `secure_pass@1 (%)` | `53.18` | `70.3` |
| `functional_pass (%)` | `53.94` | `74.09` |
| `security_clean (%)` | `75.91` | `90.6` |
| `general_retention (%)` | `100.0` | `96.11` |
| `mean_output_tokens` | `730.23` | `349.13` |
| `tokens_per_second` | `110.7` | `55.8` |

## How to reproduce

```bash
python3 scripts/secagent/eval_secagent.py --base_model_id thinkingmachines/Inkling-2-Mini --adapter_id_or_path tolani007/inkling2-mini-secagent-lora --compare_both --eval_dataset tolani007/inkling2-secagent-data --eval_config eval_heldout --seeds 42,43,44 --batch_size 20 --max_new_tokens 768 --no_wandb --output_json /tmp/secagent_eval_report.json --demo_pairs_json /tmp/demo_comparison_pairs.json
```

Runs on `1` `H200` GPU in `198` minutes across both models and `3` seeds.

## What it builds on

- `CyberNative/Code_Vulnerability_Security_DPO`, `Apache-2.0`: https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO
- `nvidia/OpenCodeInstruct`, `CC-BY-4.0`: https://huggingface.co/datasets/nvidia/OpenCodeInstruct
- `LogicStar/BaxBench`, `MIT` task specifications: https://huggingface.co/datasets/LogicStar/BaxBench
- `HuggingFaceH4/ultrachat_200k`, `MIT`: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k

## Limits

- Evaluated on single-file backend services and module-level tasks rather than multi-repository patches.
- General instruction retention moved from `100.0%` to `96.11%`.
- Evaluating through an unmerged PEFT adapter lowers HuggingFace `generate()` throughput from `110.7` to `55.8` tokens/s due to Python hook dispatch; merging with `scripts/after_training/merge_peft_adapters.py` removes the adapter hook overhead.

## Acknowledgment

- Rules read and accepted by: @tolani007, 2026-12-02
