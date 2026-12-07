"""Reproduce every table and figure from the raw data: `python run_all.py`.

Steps run as separate processes, in order, so each one only sees the files the
previous steps wrote; that is the same as running them by hand one at a time.
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["01_load_clean", "02_benchmark_ols", "03_entropy_balancing",
         "04_dml", "05_trimming", "06_tables_figures", "07_placebo"]

if __name__ == "__main__":
    src = Path(__file__).resolve().parent / "src"
    for step in STEPS:
        start = time.time()
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(src / f"{step}.py")], check=True)
        print(f"({time.time() - start:.0f}s)", flush=True)
