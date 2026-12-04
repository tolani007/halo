#!/usr/bin/env python
"""Redact secrets from agent session transcripts and package trajectories.tar.gz for Halo Competition."""

import argparse
import json
from pathlib import Path
import re
import tarfile
import tempfile

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{10,}"), "hf_REDACTED"),
    ("wc_api_key", re.compile(r"wc-[A-Za-z0-9_\-]{10,}"), "wc-REDACTED"),
    ("baseten_dot_key", re.compile(r"\b[A-Za-z0-9]{8}\.[A-Za-z0-9]{28,44}\b"), "b10_REDACTED"),
    ("baseten_prefix_key", re.compile(r"b10_[A-Za-z0-9_.\-]{10,}"), "b10_REDACTED"),
    ("wandb_v1_key", re.compile(r"wandb_v1_[A-Za-z0-9_\-]{10,}"), "wandb_v1_REDACTED"),
    ("github_classic_pat", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}"), "ghp_REDACTED"),
    ("github_fine_pat", re.compile(r"github_pat_[A-Za-z0-9_]{16,}"), "github_pat_REDACTED"),
    ("openai_sk_key", re.compile(r"\bsk-(?!REDACTED)[A-Za-z0-9_\-]{16,}"), "sk-REDACTED"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AKIA_REDACTED"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"), "AIza_REDACTED"),
    ("modal_token", re.compile(r"\ba[ks]-[A-Za-z0-9]{20,}\b"), "modal_REDACTED"),
    (
        "env_var_assignment",
        re.compile(
            r"((?:HF_TOKEN|WANDB_API_KEY|BASETEN_API_KEY|WHITECIRCLE_API_KEY|GITHUB_PAT)"
            r"""\s*[=:]\s*(?:\\?["'])?)(?!REDACTED)[A-Za-z0-9._\-]{10,}"""
        ),
        r"\1REDACTED",
    ),
    ("bearer_header", re.compile(r"(Bearer\s+)(?!REDACTED)[A-Za-z0-9._\-]{12,}"), r"\1REDACTED"),
)


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace every matched credential pattern while preserving JSON escaping and structure."""
    counts: dict[str, int] = {}
    out = text
    for name, pattern, replacement in SECRET_PATTERNS:
        out, num = pattern.subn(replacement, out)
        if num:
            counts[name] = counts.get(name, 0) + num
    return out, counts


def verify_clean(text: str) -> None:
    """Raise RuntimeError if any secret pattern still matches after redaction."""
    for name, pattern, _ in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            token = match.group(0)
            if "REDACTED" not in token:
                raise RuntimeError(f"Unredacted pattern {name!r} remained after scrubbing.")


def main() -> None:
    """Scrub session JSONL files, stage clean directory for TruffleHog scan, and build trajectories.tar.gz."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript_jsonl", type=Path, required=True)
    parser.add_argument("--stage_dir", type=Path, default=Path("/tmp/secagent_trajectories_stage/trajectories"))
    parser.add_argument("--output_archive", type=Path, default=Path("trajectories.tar.gz"))
    args = parser.parse_args()

    raw_lines = args.transcript_jsonl.read_text(encoding="utf-8", errors="replace").splitlines()
    cleaned_lines: list[str] = []
    total_counts: dict[str, int] = {}

    for idx, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        scrubbed, counts = redact_text(line)
        for k, v in counts.items():
            total_counts[k] = total_counts.get(k, 0) + v
        # Ensure valid JSON per line after redaction
        parsed = json.loads(scrubbed)
        cleaned_lines.append(json.dumps(parsed, ensure_ascii=False))

    joined = "\n".join(cleaned_lines) + "\n"
    verify_clean(joined)

    args.stage_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.stage_dir / "antigravity_main_session.jsonl"
    out_jsonl.write_text(joined, encoding="utf-8")

    meta = {
        "agent": "Antigravity",
        "model": "Gemini 4 Carbon",
        "track": "ft-inkling",
        "num_events": len(cleaned_lines),
        "redacted_pattern_counts": total_counts,
    }
    (args.stage_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    args.output_archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False, dir=str(args.output_archive.parent)) as tmp:
        tmp_path = Path(tmp.name)
    with tarfile.open(tmp_path, "w:gz") as tar:
        tar.add(args.stage_dir, arcname="trajectories")
    tmp_path.replace(args.output_archive)

    size_mb = args.output_archive.stat().st_size / (1024 * 1024)
    print(
        f"Packaged {len(cleaned_lines)} cleaned events into {args.output_archive} "
        f"({size_mb:.2f} MB) | Redacted counts: {json.dumps(total_counts)}"
    )


if __name__ == "__main__":
    main()
