# -*- coding: utf-8 -*-
"""Reject workstation paths, common credential patterns, and large binary weights."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TEXT_EXTENSIONS = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".tex", ".cff"}
FORBIDDEN = [
    re.compile(r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/]", re.I),
    re.compile(r"(?<![\w])/(?:home|Users|root)/[^/\r\n\"'<>]+"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:proxy-)?authorization\s*[:=]\s*[\"']?\s*(?:bearer|basic)\s+[A-Za-z0-9+/_=.-]{8,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|pwd)\b\s*[:=]\s*[\"'][^\"'\r\n]{8,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?i)\b[a-z0-9._%+-]{1,64}@[a-z0-9.-]{1,253}\.[a-z]{2,63}\b"),
]
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}

def main():
    problems = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() in WEIGHT_SUFFIXES:
            problems.append(f"weight/binary checkpoint: {path.relative_to(ROOT)}")
        if path.suffix.lower() not in TEXT_EXTENSIONS or path.stat().st_size > 8_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            continue
        for pattern in FORBIDDEN:
            if pattern.search(text):
                problems.append(f"forbidden pattern {pattern.pattern}: {path.relative_to(ROOT)}")
    if problems:
        raise SystemExit("Public snapshot check failed:\n" + "\n".join(problems))
    print("Public snapshot check passed: no user paths, email addresses, common credential/key patterns, or model weights.")

if __name__ == "__main__":
    main()
