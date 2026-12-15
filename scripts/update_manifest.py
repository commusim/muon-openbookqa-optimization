# -*- coding: utf-8 -*-
"""Regenerate SHA256 for the published snapshot after intentional changes."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "2026_12_文件SHA256.json"

def snapshot_files():
    """Cover tracked files plus intentional untracked, non-ignored deliverables."""
    raw = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT,
    )
    names = sorted(x.decode('utf-8') for x in raw.split(b'\0') if x)
    return [ROOT/name for name in names if name != MANIFEST.name and (ROOT/name).is_file()]

def main():
    files = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot_files()}
    MANIFEST.write_text(json.dumps({"algorithm": "SHA256", "files": files}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(files)} SHA256 entries to {MANIFEST.name}")

if __name__ == "__main__":
    main()
