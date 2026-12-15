# -*- coding: utf-8 -*-
"""Verify the published snapshot against its SHA256 manifest."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "2026_12_文件SHA256.json"

def main():
    recorded = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))["files"]
    actual_paths = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*") if p.is_file() and p != MANIFEST and ".git" not in p.parts and "__pycache__" not in p.parts}
    assert set(recorded) == set(actual_paths), {"missing": sorted(set(recorded)-set(actual_paths)), "unrecorded": sorted(set(actual_paths)-set(recorded))}
    bad = [name for name, digest in recorded.items() if hashlib.sha256(actual_paths[name].read_bytes()).hexdigest() != digest]
    assert not bad, f"SHA256 mismatch: {bad}"
    print(f"Manifest passed: {len(recorded)} files match their published SHA256.")

if __name__ == "__main__":
    main()
