# -*- coding: utf-8 -*-
"""Verify the published snapshot against its SHA256 manifest."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "2026_12_文件SHA256.json"

def main():
    recorded = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))["files"]
    raw = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT,
    )
    names = sorted(x.decode('utf-8') for x in raw.split(b'\0') if x)
    actual_paths = {name: ROOT/name for name in names if name != MANIFEST.name and (ROOT/name).is_file()}
    assert set(recorded) == set(actual_paths), {"missing": sorted(set(recorded)-set(actual_paths)), "unrecorded": sorted(set(actual_paths)-set(recorded))}
    bad = [name for name, digest in recorded.items() if hashlib.sha256(actual_paths[name].read_bytes()).hexdigest() != digest]
    assert not bad, f"SHA256 mismatch: {bad}"
    print(f"Manifest passed: {len(recorded)} files match their published SHA256.")

if __name__ == "__main__":
    main()
