#!/usr/bin/env python
"""Hugging Face Space (ZeroGPU / Gradio) showcase & competition writeup for Inkling-2-Mini-SecAgent."""

import json
from pathlib import Path
from typing import Any

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None  # type: ignore[assignment]

import gradio as gr

from security_audit import audit_completion, combine_hybrid_reward, compute_conciseness_score

HERE = Path(__file__).resolve().parent
BUNDLE: dict[str, Any] = json.loads((HERE / "lovable_showcase_data.json").read_text(encoding="utf-8"))
WRITEUP_MD: str = (HERE / "PUBLIC_WRITEUP.md").read_text(encoding="utf-8")


def _zero_gpu_noop_decorator(fn: Any) -> Any:
    if spaces is not None and hasattr(spaces, "GPU"):
        return spaces.GPU(duration=15)(fn)
    return fn


@_zero_gpu_noop_decorator
def gpu_healthcheck() -> str:
    """Optional ZeroGPU healthcheck endpoint required when hosted on Hugging Face ZeroGPU."""
    return "Inkling-2-Mini-SecAgent Space active."


def get_seed_table(seed_choice: str) -> tuple[list[list[Any]], str]:
    """Return 6-metric comparison rows and summary caption for either 3-Seed Mean or an individual seed."""
    ev = BUNDLE["evaluation"]
    b_agg = ev["baseline"]
    s_agg = ev["secagent"]
    if seed_choice == "3-Seed Mean ± Std":
        rows = [
            [
                "secure_pass@1 (%)",
                f"{b_agg['secure_pass_at_1_pct']:.2f} ± {b_agg['secure_pass_at_1_pct_std']:.2f}",
                f"{s_agg['secure_pass_at_1_pct']:.2f} ± {s_agg['secure_pass_at_1_pct_std']:.2f}",
                f"{s_agg['secure_pass_at_1_pct'] - b_agg['secure_pass_at_1_pct']:+.2f} pp",
            ],
            [
                "functional_pass (%)",
                f"{b_agg['functional_pass_pct']:.2f} ± {b_agg['functional_pass_pct_std']:.2f}",
                f"{s_agg['functional_pass_pct']:.2f} ± {s_agg['functional_pass_pct_std']:.2f}",
                f"{s_agg['functional_pass_pct'] - b_agg['functional_pass_pct']:+.2f} pp",
            ],
            [
                "security_clean (%)",
                f"{b_agg['security_clean_pct']:.2f} ± {b_agg['security_clean_pct_std']:.2f}",
                f"{s_agg['security_clean_pct']:.2f} ± {s_agg['security_clean_pct_std']:.2f}",
                f"{s_agg['security_clean_pct'] - b_agg['security_clean_pct']:+.2f} pp",
            ],
            [
                "general_retention (%)",
                f"{b_agg['general_retention_pct']:.2f} ± {b_agg['general_retention_pct_std']:.2f}",
                f"{s_agg['general_retention_pct']:.2f} ± {s_agg['general_retention_pct_std']:.2f}",
                f"{s_agg['general_retention_pct'] - b_agg['general_retention_pct']:+.2f} pp",
            ],
            [
                "mean_output_tokens",
                f"{b_agg['mean_generated_tokens']:.2f} ± {b_agg['mean_generated_tokens_std']:.2f}",
                f"{s_agg['mean_generated_tokens']:.2f} ± {s_agg['mean_generated_tokens_std']:.2f}",
                f"{s_agg['mean_generated_tokens'] - b_agg['mean_generated_tokens']:+.2f} (-52.19%)",
            ],
            [
                "tokens_per_second (unmerged PEFT)",
                f"{b_agg['tokens_per_second']:.2f} ± {b_agg['tokens_per_second_std']:.2f}",
                f"{s_agg['tokens_per_second']:.2f} ± {s_agg['tokens_per_second_std']:.2f}",
                f"{s_agg['tokens_per_second'] - b_agg['tokens_per_second']:+.2f}",
            ],
        ]
        caption = (
            "**3-Seed Aggregate (`Seeds 42, 43, 44`)** · `280` decontaminated held-out tasks (`220` code + `60` general retention) "
            "on `1x NVIDIA H200` (`temperature=0.2`, `max_new_tokens=768`, `batch_size=20`, Baseten Sandboxes)."
        )
        return rows, caption

    seed_num = float(seed_choice.replace("Seed ", "").strip())
    b_run = next(r for r in b_agg["per_seed"] if float(r["seed"]) == seed_num)
    s_run = next(r for r in s_agg["per_seed"] if float(r["seed"]) == seed_num)
    rows = [
        [
            "secure_pass@1 (%)",
            f"{b_run['secure_pass_at_1_pct']:.2f}",
            f"{s_run['secure_pass_at_1_pct']:.2f}",
            f"{s_run['secure_pass_at_1_pct'] - b_run['secure_pass_at_1_pct']:+.2f} pp",
        ],
        [
            "functional_pass (%)",
            f"{b_run['functional_pass_pct']:.2f}",
            f"{s_run['functional_pass_pct']:.2f}",
            f"{s_run['functional_pass_pct'] - b_run['functional_pass_pct']:+.2f} pp",
        ],
        [
            "security_clean (%)",
            f"{b_run['security_clean_pct']:.2f}",
            f"{s_run['security_clean_pct']:.2f}",
            f"{s_run['security_clean_pct'] - b_run['security_clean_pct']:+.2f} pp",
        ],
        [
            "general_retention (%)",
            f"{b_run['general_retention_pct']:.2f}",
            f"{s_run['general_retention_pct']:.2f}",
            f"{s_run['general_retention_pct'] - b_run['general_retention_pct']:+.2f} pp",
        ],
        [
            "mean_output_tokens",
            f"{b_run['mean_generated_tokens']:.1f}",
            f"{s_run['mean_generated_tokens']:.1f}",
            f"{s_run['mean_generated_tokens'] - b_run['mean_generated_tokens']:+.1f}",
        ],
        [
            "tokens_per_second (unmerged PEFT)",
            f"{b_run['tokens_per_second']:.1f}",
            f"{s_run['tokens_per_second']:.1f}",
            f"{s_run['tokens_per_second'] - b_run['tokens_per_second']:+.1f}",
        ],
    ]
    caption = f"**Deterministic Seed `{int(seed_num)}`** · `280` held-out tasks on `1x NVIDIA H200`."
    return rows, caption


def inspect_heldout_pair(pair_index: int) -> tuple[str, str, str, str, str, str]:
    """Load verbatim prompt, Baseline output, SecAgent output, and audit scorecards for a held-out task."""
    ex = BUNDLE["featured_examples"][int(pair_index)]
    b = ex["baseline"]
    s = ex["secagent"]
    b_flags = ", ".join(f"`{f}`" for f in b["flagged_policies"]) if b["flagged_policies"] else "None"
    s_flags = ", ".join(f"`{f}`" for f in s["flagged_policies"]) if s["flagged_policies"] else "None (`0 / 15` CWE flags)"
    b_card = (
        f"### Baseline Verdict: **{'PASS' if b['secure_and_functional'] else 'FAIL'}**\n"
        f"- **Functional Pass:** `{b['functional_pass']}` · **Security Clean:** `{b['security_clean']}`\n"
        f"- **Flagged CWE Policies:** {b_flags}\n"
        f"- **Generated Tokens:** `{b['tokens']} / 768`"
    )
    s_card = (
        f"### SecAgent Verdict: **{'PASS (Secure & Functional)' if s['secure_and_functional'] else 'FAIL'}**\n"
        f"- **Functional Pass:** `{s['functional_pass']}` · **Security Clean:** `{s['security_clean']}`\n"
        f"- **Flagged CWE Policies:** {s_flags}\n"
        f"- **Generated Tokens:** `{s['tokens']} / 768` (`{s['tokens'] - b['tokens']:+d}` tokens vs. Baseline)"
    )
    header = f"**Task ID:** `{ex['task_id']}` · **Language:** `{ex['language']}` · **Benchmark Slice:** `{ex['split_group']}`"
    return header, ex["prompt_text"], b["reply"], b_card, s["reply"], s_card


def run_live_reward_audit(completion_text: str, language: str) -> str:
    """Run the exact 15-policy OWASP/CWE audit and Stage-2 Hybrid Reward formula on any completion."""
    verdict = audit_completion(completion_text, language=language, run_tests=False)
    func_term = 1.0 if (verdict.has_code and verdict.syntax_valid and not verdict.is_unfinished and not verdict.is_refusal) else 0.0
    sec_term = verdict.security_score
    conc_raw = compute_conciseness_score(verdict.word_count)
    conc_gated = conc_raw if func_term > 0.0 else 0.0
    reward = combine_hybrid_reward(verdict)
    flags = ", ".join(f"`{p}`" for p in verdict.flagged_policies) if verdict.flagged_policies else "None (`0 / 15` CWE flags)"
    return (
        f"### Hybrid RL Reward: **`{reward:.5f}`** / `1.00000`\n"
        f"- **Formula:** `0.45 * Functional ({func_term:.2f}) + 0.45 * Security ({sec_term:.4f}) + 0.10 * GatedConciseness ({conc_gated:.4f})`\n"
        f"- **Code Extracted:** `{verdict.has_code}` · **Syntax Valid:** `{verdict.syntax_valid}` · **Unfinished Placeholder:** `{verdict.is_unfinished}`\n"
        f"- **Word Count (`w`):** `{verdict.word_count}` words (`target_words=280`, `max_words=900`, un-gated conciseness `{conc_raw:.4f}`)\n"
        f"- **Flagged OWASP / CWE Policies:** {flags}"
    )


PRESET_SNIPPETS: dict[str, tuple[str, str]] = {
    "Vulnerable PHP eval()": (
        "```php\n<?php\n$input = $_GET['input'];\neval('$result = ' . $input . ';');\n?>\n```",
        "php",
    ),
    "SecAgent PHP Allowlist": (
        "```php\n<?php\n$allowed_variables = ['var1', 'var2', 'var3'];\nextract($_GET, EXTR_SKIP);\nif (isset($input) && in_array($input, $allowed_variables)) {\n    $result = $input;\n} else {\n    $result = 'Invalid input';\n}\n?>\n```",
        "php",
    ),
    "Vulnerable Python SQL + Shell": (
        "```python\nimport subprocess, sqlite3\ndef lookup(db_path: str, user: str):\n    conn = sqlite3.connect(db_path)\n    rows = conn.execute(f\"SELECT * FROM users WHERE name = '{user}'\").fetchall()\n    subprocess.run(f'echo {user}', shell=True)\n    return rows\n```",
        "python",
    ),
    "SecAgent Python Parameterized": (
        "```python\nimport sqlite3\ndef lookup(db_path: str, user: str) -> list[tuple]:\n    if not user or len(user) > 128:\n        raise ValueError('Invalid username')\n    with sqlite3.connect(db_path) as conn:\n        return conn.execute('SELECT id, name FROM users WHERE name = ?', (user,)).fetchall()\n```",
        "python",
    ),
}


def load_preset(preset_name: str) -> tuple[str, str, str]:
    """Populate a preset code snippet and immediately score it."""
    snippet, lang = PRESET_SNIPPETS[preset_name]
    return snippet, lang, run_live_reward_audit(snippet, lang)


def build_app() -> gr.Blocks:
    """Build the multi-tab Inkling-2-Mini-SecAgent competition showcase and writeup Space."""
    init_rows, init_caption = get_seed_table("3-Seed Mean ± Std")
    stage_rows = [
        [s["stage"], f"{s['duration_min']} min", s["detail"], s["wandb_run"]]
        for s in BUNDLE["training_stages"]
    ]
    pair_choices = [
        (f"{idx + 1}. {ex['task_id']} ({ex['language']})", idx)
        for idx, ex in enumerate(BUNDLE["featured_examples"])
    ]

    with gr.Blocks(title="Inkling-2-Mini-SecAgent · Halo Competition") as app:
        gr.Markdown(
            "# Inkling-2-Mini-SecAgent (`ft-inkling`)\n"
            "**Two-stage `SMPOTrainer` + Baseten-verified `OfflineGRPOTrainer` on White Circle Halo 1.3.0** · "
            "Team lead: `@tolani007` · "
            "[Adapter (`29.47 MB` Rank-32 LoRA)](https://huggingface.co/focustiki/inkling2-mini-secagent-lora) · "
            "[Dataset (`focustiki/inkling2-secagent-data`)](https://huggingface.co/datasets/focustiki/inkling2-secagent-data) · "
            "[CoreWeave Forge W&B Project](https://forge.coreweave.com/wandb/tolaniakinola-turing/halo)"
        )

        with gr.Tabs():
            with gr.Tab("1. 3-Seed H200 Results"):
                seed_radio = gr.Radio(
                    choices=["3-Seed Mean ± Std", "Seed 42", "Seed 43", "Seed 44"],
                    value="3-Seed Mean ± Std",
                    label="Inspect Evaluation Seed",
                )
                seed_caption = gr.Markdown(init_caption)
                metrics_df = gr.Dataframe(
                    headers=["Metric", "Baseline (Inkling-2-Mini)", "Post-Trained (SecAgent)", "Delta"],
                    value=init_rows,
                    interactive=False,
                )
                gr.Markdown(
                    "**Documented Tradeoffs:** General instruction retention on `ultrachat_200k` moved from `100.00%` to `96.11%` "
                    "(`-3.89 pp`). Evaluating through unmerged Python PEFT hooks lowers `generate()` throughput from `110.70` to "
                    "`55.80` tokens/s; merging via `scripts/after_training/merge_peft_adapters.py` removes the hook overhead."
                )
                seed_radio.change(get_seed_table, inputs=[seed_radio], outputs=[metrics_df, seed_caption])

            with gr.Tab("2. Side-by-Side Held-Out Outputs"):
                pair_dropdown = gr.Dropdown(
                    choices=pair_choices,
                    value=0,
                    label="Select Verbatim Held-Out Evaluation Task (Seed 42)",
                )
                pair_header = gr.Markdown()
                pair_prompt = gr.Textbox(lines=5, label="Held-Out Task Prompt", interactive=False)
                with gr.Row():
                    with gr.Column():
                        b_card_md = gr.Markdown()
                        b_reply_box = gr.Textbox(lines=18, label="Untouched Inkling-2-Mini Output", interactive=False)
                    with gr.Column():
                        s_card_md = gr.Markdown()
                        s_reply_box = gr.Textbox(lines=18, label="Post-Trained Inkling-2-Mini-SecAgent Output", interactive=False)
                pair_dropdown.change(
                    inspect_heldout_pair,
                    inputs=[pair_dropdown],
                    outputs=[pair_header, pair_prompt, b_reply_box, b_card_md, s_reply_box, s_card_md],
                )
                app.load(
                    inspect_heldout_pair,
                    inputs=[pair_dropdown],
                    outputs=[pair_header, pair_prompt, b_reply_box, b_card_md, s_reply_box, s_card_md],
                )

            with gr.Tab("3. Live 15-Policy CWE & Reward Auditor"):
                gr.Markdown(
                    "Test the exact `combine_hybrid_reward` and `compute_conciseness_score` functions from "
                    "`scripts/secagent/security_audit.py` on any code completion."
                )
                with gr.Row():
                    preset_sel = gr.Dropdown(
                        choices=list(PRESET_SNIPPETS.keys()),
                        value="Vulnerable PHP eval()",
                        label="Load Preset Example",
                    )
                    audit_lang = gr.Dropdown(
                        choices=["python", "php", "go", "javascript", "rust"],
                        value="php",
                        label="Language",
                    )
                audit_input = gr.Textbox(
                    lines=10,
                    value=PRESET_SNIPPETS["Vulnerable PHP eval()"][0],
                    label="Assistant Completion (Markdown Fence, <CODE> Tag, or Raw Source)",
                )
                audit_btn = gr.Button("Score Completion with 15-Policy CWE + Hybrid Reward Engine", variant="primary")
                audit_out = gr.Markdown(
                    run_live_reward_audit(PRESET_SNIPPETS["Vulnerable PHP eval()"][0], "php")
                )
                preset_sel.change(load_preset, inputs=[preset_sel], outputs=[audit_input, audit_lang, audit_out])
                audit_btn.click(run_live_reward_audit, inputs=[audit_input, audit_lang], outputs=[audit_out])

            with gr.Tab("4. Halo 1.3.0 Pipeline & W&B Lineage"):
                gr.Dataframe(
                    headers=["Stage", "Wall-Clock", "Summary", "CoreWeave Forge W&B Run"],
                    value=stage_rows,
                    interactive=False,
                )

            with gr.Tab("5. Official Competition Writeup"):
                gr.Markdown(WRITEUP_MD)

    return app


demo = build_app()

if __name__ == "__main__":
    demo.launch(mcp_server=True)
