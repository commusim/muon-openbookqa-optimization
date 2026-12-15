# -*- coding: utf-8 -*-
"""Run the published offline checks without training or downloading weights."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = [
    ROOT / "2026_10_Muon知识QA优化大作业/code/2026_10_自检.py",
    ROOT / "2026_11_优化补充实验/code/2026_12_结果核验.py",
    ROOT / "2026_11_优化补充实验/code/2026_12_扩充报告数据核验.py",
    ROOT / "2026_11_优化补充实验/code/2026_11_SGD受控验证.py",
]

def main():
    env = dict(os.environ, PYTHONUTF8="1")
    for script in CHECKS:
        print(f"\n=== {script.relative_to(ROOT)} ===", flush=True)
        subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, check=True)
    print("\nAll offline verification checks passed.", flush=True)

if __name__ == "__main__":
    main()
