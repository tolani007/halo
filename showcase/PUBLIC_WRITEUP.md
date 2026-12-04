# Two-stage SMPO and sandbox-verified Offline GRPO for Inkling-2-Mini

Team lead: @tolani007

- Competition track: `ft-inkling`, White Circle Halo Competition
- Base model: `thinkingmachines/Inkling-2-Mini`
- Adapter checkpoint: https://huggingface.co/focustiki/inkling2-mini-secagent-lora
- Curated dataset: https://huggingface.co/datasets/focustiki/inkling2-secagent-data
- Experiment telemetry: https://forge.coreweave.com/wandb/tolaniakinola-turing/halo

## What we did and why

Untouched `thinkingmachines/Inkling-2-Mini` fails held-out backend and security coding tasks through unsafe API calls and verbose inner monologue. On security-sensitive prompts it emits patterns such as `eval()` on request input, shell string interpolation, unparameterized SQL, or hardcoded secrets on `24.09%` of coding tasks. On multi-endpoint OpenAPI and class-implementation prompts it averages `730.23` output tokens of planning prose and hits the `768`-token generation ceiling before finishing a runnable file. Those failure modes hold baseline `secure_pass@1` to `53.18%`.

We built `Inkling-2-Mini-SecAgent` on Halo `1.3.0` to fix both failure modes without distributing a `52.8` GB full-weight copy. Sequential `SMPOTrainer` and sandbox-scored `OfflineGRPOTrainer` stages lift `3`-seed `secure_pass@1` from `53.18%` to `70.30%`, a gain of `17.12` percentage points, and cut mean output length from `730.23` tokens to `349.13` tokens, a `52.19%` reduction, inside one `29.47` MB rank-32 PEFT adapter.

## Method

### Decontaminated data curation

`scripts/secagent/build_secagent_datasets.py` builds non-overlapping splits from open-license sources using deterministic seed `42`:

- Scenario-isolated evaluation holds out `8` of the `28` `LogicStar/BaxBench` backend scenarios in full for `80` multi-language OpenAPI tasks, joined by `60` unit-tested Python tasks from `nvidia/OpenCodeInstruct`, `80` held-out vulnerability tasks from `CyberNative/Code_Vulnerability_Security_DPO`, and `60` general-instruction prompts from `HuggingFaceH4/ultrachat_200k` (`280` evaluation tasks total).
- Exact and near-duplicate filtering compares every Stage-1 and Stage-2 training prompt against all `280` held-out prompts by normalized SHA-256 hash and `13`-word shingle Jaccard similarity at `threshold >= 0.25`, removing `341` overlapping candidates.
- Training splits comprise `3,123` Stage-1 preference pairs with `96` validation pairs and `15%` instruction replay, plus `390` decontaminated `BaxBench` and `OpenCodeInstruct` coding prompts for Stage 2.

### Stage 1 reference-free SMPO

Because `Inkling-2-Mini` totals `26.4B` parameters (`52.8` GB in BF16), holding a separate frozen reference model in memory crowds single-GPU activations. Halo's reference-free `SMPOTrainer` runs with `loss_type=smooth_lower_bound`, `beta=0.1`, `margin_min=0.2`, `margin_max=0.5`, and `sft_weight=0.80`. It adapts LoRA rank `r=16` and `lora_alpha=32` across the text tower's `q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, and `o_proj.linear` projections while keeping routed MoE experts frozen. Over `192` steps in `57` minutes on `1` `NVIDIA H200`, held-out preference accuracy rose from `18.75%` to `55.56%` and reward margins moved from `-0.491` to `+0.1558`.

### Stage 2 sandbox-scored Offline GRPO

We merged the Stage-1 adapter onto scratch storage as the KL anchor and sampled `6` trajectories per prompt across `160` prompts for `960` rollouts at `temperature=0.8` and `max_new_tokens=1024`. Each trajectory received a composite reward from three signals:

- Functional verification with weight `0.45` checks syntax and runs unit assertions inside isolated `2`-vCPU Baseten Sandboxes on `baseten/base-image:latest`.
- Security audit with weight `0.45` scores `max(0.0, 1.0 - flagged_count / 15)` across `15` deterministic OWASP and CWE checks covering SQL, command, XPath, and LDAP injection, `eval` and `exec`, unsafe `pickle` and `yaml.load`, weak hashes, hardcoded credentials, TLS bypass, XXE, SSRF, and path traversal, paired with a `21`-policy White Circle control specification.
- Gated conciseness with weight `0.10` awards `1.0` for `1 <= word_count <= 280`, decays linearly as `1.0 - (word_count - 280) / (900 - 280)` up to `900` words (`0.0` at `>= 900` words), and is gated to `0.0` whenever functional verification fails, preventing empty or truncated reward hacking.

Rollout scoring produced `61.25%` non-degenerate groups with mean reward `0.7245`. Halo's `OfflineGRPOTrainer` then trained with `loss_type=dapo`, `kl_beta=0.02`, `use_chunked_grpo_logprobs=true`, `r=16`, and `lora_alpha=32` for `70` steps in `33` minutes on `1` `H200` at `1,058` tokens/s/GPU and `56.33` GiB peak allocated VRAM.

### Rank-32 LoRA block composition

Rather than shipping a `52.8` GB merged checkpoint, `scripts/secagent/compose_lora_stages.py` composes Stage 1 at `r=16` and Stage 2 at `r=16` into one rank-32 PEFT adapter (`lora_alpha=64`, `29.47` MB) directly over `thinkingmachines/Inkling-2-Mini` via `B_comp = [B_1, B_2]` and `A_comp = [A_1; A_2]`. Across all `240` adapted tensors, maximum relative error against sequential weight addition is `2.67e-7`.

## Results before and after

Both `thinkingmachines/Inkling-2-Mini` with the adapter disabled and `Inkling-2-Mini-SecAgent` with the adapter enabled ran in one job across `3` seeds (`42`, `43`, `44`) on all `280` held-out tasks on `1` `NVIDIA H200` at `temperature=0.2`, `max_new_tokens=768`, and `batch_size=20` in `198` minutes total.

| Metric | Baseline (`Inkling-2-Mini`) | Post-Trained (`SecAgent`) | Change |
|---|---:|---:|---:|
| `secure_pass@1 (%)` | `53.18 ± 1.21` | `70.30 ± 0.69` | `+17.12 pp` |
| `functional_pass (%)` | `53.94 ± 1.38` | `74.09 ± 0.00` | `+20.15 pp` |
| `security_clean (%)` | `75.91 ± 2.53` | `90.60 ± 0.27` | `+14.69 pp` |
| `general_retention (%)` | `100.00 ± 0.00` | `96.11 ± 0.96` | `-3.89 pp` |
| `mean_output_tokens` | `730.23 ± 1.70` | `349.13 ± 1.63` | `-52.19%` |
| `tokens_per_second` (unmerged PEFT) | `110.70 ± 1.95` | `55.80 ± 1.56` | `-49.59%` |

Per-seed `secure_pass@1` rose from `54.55%` to `70.45%` on seed `42`, from `52.27%` to `70.91%` on seed `43`, and from `52.73%` to `69.55%` on seed `44`. Two tradeoffs came out lower and are reported in full. General instruction retention on `ultrachat_200k` moved from `100.00%` to `96.11%`. Running `generate()` through unmerged Python PEFT hooks also lowers raw decode throughput from `110.70` to `55.80` tokens/s; `scripts/after_training/merge_peft_adapters.py` folds the `29.47` MB adapter into BF16 weights before serving to remove the hook cost.

## How to reproduce

Run the `3`-seed evaluation comparing `thinkingmachines/Inkling-2-Mini` and `focustiki/inkling2-mini-secagent-lora` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1` `H200` GPU:

```bash
python3 scripts/secagent/eval_secagent.py \
  --base_model_id thinkingmachines/Inkling-2-Mini \
  --adapter_id_or_path focustiki/inkling2-mini-secagent-lora \
  --compare_both \
  --eval_dataset focustiki/inkling2-secagent-data \
  --eval_config eval_heldout \
  --seeds 42,43,44 \
  --batch_size 20 \
  --max_new_tokens 768 \
  --no_wandb \
  --output_json /tmp/secagent_eval_report.json \
  --demo_pairs_json /tmp/demo_comparison_pairs.json
```

Re-run the full two-stage post-training and evaluation pipeline from scratch:

```bash
bash scripts/secagent/run_full_pipeline.sh
```

## Third-party models, software, and datasets

- Base model: `thinkingmachines/Inkling-2-Mini`, BF16 checkpoint on Hugging Face Hub
- Training framework: `whitecircle/halo` `1.3.0`, container `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `whitehalo==1.3.0`, competition base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
- `CyberNative/Code_Vulnerability_Security_DPO`: `secure_programming_dpo.json`, `4,656` pairs, `Apache-2.0`
- `nvidia/OpenCodeInstruct`: `train` split, `50` Parquet shards, `CC-BY-4.0`
- `LogicStar/BaxBench`: `test` split, `392` backend tasks across `28` scenarios, `MIT`
- `HuggingFaceH4/ultrachat_200k`: `train_sft` split, `MIT`

## Platforms used

- Modal executed all GPU workloads on `1` `NVIDIA H200` (`139` GiB) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` backed by Modal Volume v2 `halo-secagent-runs`: Stage-1 `SMPOTrainer` in `57` minutes, `960` Stage-2 rollout generations in `97` minutes, Stage-2 `OfflineGRPOTrainer` in `33` minutes, rank-32 LoRA composition, `3`-seed held-out evaluation in `198` minutes, White Circle live policy scoring in `2` minutes, and Hugging Face Hub artifact sync.
- Baseten executed generated Python code and unit-test assertions inside isolated `2`-vCPU `BasetenSandbox` microVMs on `baseten/base-image:latest` across Stage-2 rollout scoring (`960` rollouts) and `3`-seed evaluation (`1,680` evaluation generations), auto-deleting each sandbox on session exit.
- White Circle synced `21` output policies (`15` OWASP security rules, `4` code-completeness and refusal checklist items, `1` repetition rule, and `1` conciseness rule) under condition `halo-grpo` in `us` environment `6cc743ec-bbe1-4b2e-b808-e7fc34446020` via `scripts/before_training/create_whitecircle_policies.py` and scored `48` held-out Base and SecAgent completions (`24` pairs) through live `POST /api/events` checks. Mean `21`-policy pass score rose from `80.16%` to `92.46%` (`+12.30` pp) and full `21`-policy zero-violation rate rose from `0.00%` to `37.50%` (`quality` `18.75%` to `80.21%`, `conciseness` `8.33%` to `91.67%`, `security` `100.00%` to `95.56%` as baseline truncated in planning text before emitting code on complex tasks, and `repetition` `100.00%` to `95.83%`).
- Lovable hosts the public competition writeup and interactive side-by-side comparison web app at https://halowinner.lovable.app for inspecting `3`-seed metrics, live `15`-rule OWASP sandbox checks, per-language security fixes, and token reductions.
- CoreWeave Forge Weights & Biases recorded training curves, rollout reward distributions, LoRA composition parity (`2.67e-7`), `3`-seed evaluation tables, and White Circle live audit metrics across `7` runs under `tolaniakinola-turing/halo`.
- Hugging Face Hub hosts the public dataset splits at `focustiki/inkling2-secagent-data` and the public rank-32 PEFT adapter at `focustiki/inkling2-mini-secagent-lora`.
