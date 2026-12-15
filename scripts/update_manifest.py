# -*- coding: utf-8 -*-
"""Regenerate SHA256 for the published snapshot after intentional changes."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "2026_12_文件SHA256.json"

def snapshot_files():
    return sorted(
        (p for p in ROOT.rglob("*") if p.is_file() and p != MANIFEST and ".git" not in p.parts and "__pycache__" not in p.parts),
        key=lambda p: p.relative_to(ROOT).as_posix(),
    )

def main():
    files = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot_files()}
    MANIFEST.write_text(json.dumps({"algorithm": "SHA256", "files": files}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(files)} SHA256 entries to {MANIFEST.name}")

if __name__ == "__main__":
    main()
