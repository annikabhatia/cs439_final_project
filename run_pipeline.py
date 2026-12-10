"""
Run the whole pipeline in order, stopping at the first step that fails.

Usage:
    python run_pipeline.py              run every step
    python run_pipeline.py --list       show the numbered steps
    python run_pipeline.py --from 6     start at step 6 (earlier outputs must exist)
    python run_pipeline.py --to 10      stop after step 10

Step 12 (the PostgreSQL database) is skipped when PGPASSWORD is not set.
"""

import argparse
import os
import subprocess
import sys

from pipeline import ROOT, STEPS


def main():
    ap = argparse.ArgumentParser(description="Run the pipeline steps in order.")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--from", dest="start", type=int, default=1, metavar="N")
    ap.add_argument("--to", dest="end", type=int, default=len(STEPS), metavar="N")
    args = ap.parse_args()

    if args.list:
        for i, step in enumerate(STEPS, 1):
            print(f"{i:>3}  {step}")
        return
    if not 1 <= args.start <= args.end <= len(STEPS):
        sys.exit(f"--from/--to must satisfy 1 <= from <= to <= {len(STEPS)}")

    for i in range(args.start, args.end + 1):
        step = STEPS[i - 1]
        if step.startswith("06_database") and not os.environ.get("PGPASSWORD"):
            print(f"\n[{i}/{len(STEPS)}] {step}: skipped (set PGPASSWORD to build the database)")
            continue
        print(f"\n[{i}/{len(STEPS)}] {step}", flush=True)
        result = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStep {i} failed ({step}). Fix it, then resume with: "
                     f"python run_pipeline.py --from {i}")
    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
