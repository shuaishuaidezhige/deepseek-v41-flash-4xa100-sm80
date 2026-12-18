#!/usr/bin/env python3
"""Automated pre-publish privacy & secret leak detector.

Scans the repository for accidentally committed private IPs, SSH keys,
internal cluster hostnames, tokens, local macOS/Linux user paths, and
private container registry references.

Exit code 0 = clean; Exit code 1 = potential leak found.
"""
from __future__ import annotations

import pathlib
import re
import sys

# Patterns that must never appear in the public repository
RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Private IPv4 address (RFC1918)",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "SSH public/private key material",
        re.compile(
            r"(?:ssh-(?:ed25519|rsa|ecdsa)\s+[A-Za-z0-9+/=]{20,}|"
            r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)"
        ),
    ),
    (
        "Hardcoded secret/token/password literal",
        re.compile(
            r"(?:(?:api[_-]?key|secret|password|passwd|bearer|token)\s*[:=]\s*['\"][A-Za-z0-9_\-\./+=]{16,}['\"]|"
            r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "Local user home path",
        re.compile(r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+"),
    ),
    (
        "Internal cluster/platform identifier",
        re.compile(r"\bk8s\d+-gpu\d+\.|\bxky\b|vllm-models-ec-|kpanda|rook-ceph01|harbor-registry", re.IGNORECASE),
    ),
]

IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv"}
# Skip scanning this script itself (contains rule regexes)
SELF_REL = pathlib.Path("scripts/privacy_check.py")


def scan(root: pathlib.Path) -> int:
    findings: list[tuple[str, int, str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORE_DIRS for part in path.parts):
            continue
        rel = path.relative_to(root)
        if rel == SELF_REL:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".zip", ".gz", ".tar", ".bin", ".pyc"}:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(lines, start=1):
            for rule_name, rx in RULES:
                for match in rx.finditer(line):
                    # Allow explicit RFC5737/example placeholders if any
                    val = match.group(0)
                    findings.append((str(rel), lineno, rule_name, val[:60]))

    if findings:
        print(f"[privacy-check] FAILED: {len(findings)} potential leak(s) detected:\n", file=sys.stderr)
        for rel, lineno, rule_name, val in findings:
            print(f"  {rel}:{lineno} [{rule_name}] -> {val!r}", file=sys.stderr)
        return 1

    print("[privacy-check] PASS: 0 sensitive leaks detected.")
    return 0


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
    sys.exit(scan(target.resolve()))
