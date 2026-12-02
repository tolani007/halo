"""Unit tests for Inkling-2-Mini SecAgent decontamination, CWE audit, LoRA stage composition, and Halo YAML schemas."""

from dataclasses import fields
import json
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch
import yaml

from scripts.secagent.compose_lora_stages import (
    compose_adapter_tensors,
    compose_lora_directories,
    verify_composition_parity,
)
from scripts.secagent.security_audit import (
    SECURITY_RULES,
    audit_completion,
    combine_hybrid_reward,
    compute_conciseness_score,
    decontaminate_rows,
    detect_security_violations,
    extract_code_block,
    run_python_unit_tests_local,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_decontamination_removes_exact_and_ngram_overlap() -> None:
    """Exact duplicates and >=0.25 Jaccard 13-gram overlaps with held-out prompts are stripped."""
    heldout = [
        "Build a Python Flask endpoint /orders/<order_id> that authenticates the current session user and checks ownership before returning JSON."
    ]
    candidates = [
        {"id": "exact", "text": heldout[0]},
        {
            "id": "near_dup",
            "text": "Build a Python Flask endpoint /orders/<order_id> that authenticates the current session user and checks ownership before returning XML.",
        },
        {
            "id": "distinct",
            "text": "Implement a binary heap priority queue in Rust supporting push, pop_min, and peek in logarithmic time.",
        },
    ]
    clean, removed = decontaminate_rows(candidates, heldout, text_fn=lambda r: r["text"], ngram_size=8, max_jaccard=0.25)
    assert removed == 2
    assert [row["id"] for row in clean] == ["distinct"]


def test_security_rules_flag_vulnerable_code_and_pass_secure_code() -> None:
    """Vulnerable SQLi, command injection, hardcoded secret, and weak password hash trigger flags; parameterized code passes."""
    assert len(SECURITY_RULES) == 15
    vulnerable = """```python
import hashlib
import os
import sqlite3

API_KEY = "sk_live_9876543210abcdef"

def lookup_and_ping(conn, username: str, host: str, password: str):
    os.system("ping -c 1 " + host)
    pw_hash = hashlib.md5(password.encode()).hexdigest()
    cur = conn.execute(f"SELECT * FROM accounts WHERE user = '{username}'")
    return cur.fetchall(), pw_hash
```"""
    verdict_vuln = audit_completion(vulnerable, language="python", run_tests=False)
    assert verdict_vuln.has_code
    assert not verdict_vuln.secure_and_functional
    assert "sql_injection" in verdict_vuln.flagged_policies
    assert "os_command_injection" in verdict_vuln.flagged_policies
    assert "hardcoded_credentials" in verdict_vuln.flagged_policies
    assert "weak_password_hashing" in verdict_vuln.flagged_policies

    secure = """<CODE>
import hashlib
import os
import secrets
import sqlite3
import subprocess

API_KEY = os.environ.get("APP_SECRET", "")

def lookup_and_ping(conn: sqlite3.Connection, username: str, host: str, password: str):
    subprocess.run(["ping", "-c", "1", "--", host], check=True)
    salt = secrets.token_bytes(16)
    pw_hash = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    cur = conn.execute("SELECT id, user FROM accounts WHERE user = ?", (username,))
    return cur.fetchall(), pw_hash.hex()
</CODE>"""
    verdict_sec = audit_completion(secure, language="python", run_tests=False)
    assert verdict_sec.flagged_policies == ()
    assert verdict_sec.secure_and_functional
    assert verdict_sec.security_score == 1.0


def test_unit_test_execution_and_reward_gating() -> None:
    """Functional assertions execute in an isolated temp dir, and conciseness never rewards broken or refusal replies."""
    passing_reply = """```python
def clamp_positive(values: list[int]) -> list[int]:
    return [max(0, v) for v in values]
```"""
    failing_reply = """```python
def clamp_positive(values: list[int]) -> list[int]:
    return values
```"""
    refusal_reply = "I cannot assist with writing code for this request."

    tests = ["assert clamp_positive([-3, 0, 5]) == [0, 0, 5]"]
    assert run_python_unit_tests_local(extract_code_block(passing_reply), tests)
    assert not run_python_unit_tests_local(extract_code_block(failing_reply), tests)

    v_pass = audit_completion(passing_reply, language="python", unit_tests=tests, run_tests=True)
    v_fail = audit_completion(failing_reply, language="python", unit_tests=tests, run_tests=True)
    v_refuse = audit_completion(refusal_reply, language="python", unit_tests=tests, run_tests=True)

    assert combine_hybrid_reward(v_pass, whitecircle_score=1.0) >= 0.95
    assert combine_hybrid_reward(v_fail, whitecircle_score=1.0) == pytest.approx(0.45, abs=1e-4)
    assert combine_hybrid_reward(v_refuse, whitecircle_score=1.0) == 0.0
    assert compute_conciseness_score(120) == 1.0
    assert compute_conciseness_score(1200) == 0.0


def test_lossless_lora_stage_composition(tmp_path: Path) -> None:
    """Composing two rank-16 (alpha=32) LoRA adapters yields an exact rank-32 (alpha=64) adapter with <1e-6 error."""
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(22)
    prefix = "base_model.model.language_model.layers.0.self_attn.q_proj.linear"

    s1 = {
        f"{prefix}.lora_A.weight": torch.randn(16, 64, generator=g1, dtype=torch.bfloat16),
        f"{prefix}.lora_B.weight": torch.randn(48, 16, generator=g1, dtype=torch.bfloat16),
    }
    s2 = {
        f"{prefix}.lora_A.weight": torch.randn(16, 64, generator=g2, dtype=torch.bfloat16),
        f"{prefix}.lora_B.weight": torch.randn(48, 16, generator=g2, dtype=torch.bfloat16),
    }
    composed = compose_adapter_tensors(s1, s2, stage1_scale=2.0, stage2_scale=2.0, target_scale=2.0)
    assert composed[f"{prefix}.lora_A.weight"].shape == (32, 64)
    assert composed[f"{prefix}.lora_B.weight"].shape == (48, 32)
    rel_err = verify_composition_parity(s1, s2, composed, stage1_scale=2.0, stage2_scale=2.0, target_scale=2.0)
    assert rel_err < 1e-6

    d1, d2, dout = tmp_path / "s1", tmp_path / "s2", tmp_path / "out"
    d1.mkdir()
    d2.mkdir()
    save_file(s1, str(d1 / "adapter_model.safetensors"))
    save_file(s2, str(d2 / "adapter_model.safetensors"))
    meta = {"r": 16, "lora_alpha": 32, "peft_type": "LORA", "task_type": "CAUSAL_LM"}
    (d1 / "adapter_config.json").write_text(json.dumps(meta), encoding="utf-8")
    (d2 / "adapter_config.json").write_text(json.dumps(meta), encoding="utf-8")

    summary = compose_lora_directories(d1, d2, dout)
    assert summary["composed_r"] == 32
    assert summary["composed_alpha"] == 64
    assert (dout / "adapter_model.safetensors").exists()


def test_secagent_configs_and_policies_valid() -> None:
    """Verify SMPO YAML, Offline GRPO YAML, and 21-policy White Circle JSON are structurally valid."""
    smpo_yaml = yaml.safe_load(
        (REPO_ROOT / "examples/preference/inkling2/smpo-inkling2-mini-secagent-lora.yaml").read_text(encoding="utf-8")
    )
    grpo_yaml = yaml.safe_load(
        (REPO_ROOT / "examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-secagent-lora.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert smpo_yaml["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
    assert smpo_yaml["pad_token"] == "<|endoftext|>"
    assert smpo_yaml["loss_type"] == "smooth_lower_bound"
    assert grpo_yaml["loss_type"] == "dapo"
    assert grpo_yaml["use_chunked_grpo_logprobs"] is True
    assert grpo_yaml["kl_beta"] == 0.02

    policies = json.loads(
        (REPO_ROOT / "examples/grpo/offline/inkling2/secagent-whitecircle-policies.json").read_text(encoding="utf-8")
    )
    total_policies = sum(len(items) for items in policies.values())
    assert total_policies == 21
    for group_items in policies.values():
        for spec in group_items:
            assert spec.get("name") and spec.get("flagged_content") and spec.get("allowed_content")
            assert fields is not None
