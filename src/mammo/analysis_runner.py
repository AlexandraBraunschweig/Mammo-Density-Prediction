"""Runs the analysis scripts in dependency order and reports what was skipped.

Each analysis is a standalone module under ``analysis/``. Anything whose inputs are
missing skips itself with a message instead of failing the run, so a clone with only the
committed CSVs still produces most of the results.
"""

from __future__ import annotations

import subprocess
import sys

from .config import ROOT

ANALYSES = [
    ("samples", "example images and the preprocessing chain", "images"),
    ("cohort", "who is in the dataset, and what confounds it", "meta.csv"),
    ("performance", "ordinal metrics, calibration, deferral", "predictions.csv"),
    ("aggregation", "image vs breast vs exam scoring", "predictions.csv"),
    ("subgroups", "subgroup performance with intervals", "predictions.csv"),
    ("representation", "linear probes on the frozen features", "embeddings.csv"),
    ("baseline", "handcrafted-feature baseline", "images"),
    ("attention", "Grad-CAM attention maps", "checkpoint + images"),
]

ANALYSIS_DIR = ROOT / "analysis"


def run_all(only: list[str] | None = None) -> int:
    selected = [a for a in ANALYSES if not only or a[0] in only]
    if only:
        unknown = set(only) - {name for name, _, _ in ANALYSES}
        if unknown:
            print(f"unknown analyses: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2

    ran, skipped, failed = [], [], []
    for name, description, needs in selected:
        print(f"\n\033[1m>>> {name}\033[0m  -  {description}")
        result = subprocess.run(
            [sys.executable, f"{name}.py"], cwd=ANALYSIS_DIR, capture_output=True, text=True
        )
        sys.stdout.write(result.stdout)

        if result.returncode == 0:
            ran.append(name)
        elif "Missing required input" in result.stdout + result.stderr:
            skipped.append((name, needs))
            print(f"    skipped - needs {needs}")
        else:
            failed.append(name)
            sys.stderr.write(result.stderr)

    print("\n" + "=" * 78)
    print(f"ran {len(ran)}, skipped {len(skipped)}, failed {len(failed)}")
    for name, needs in skipped:
        print(f"  skipped {name} (needs {needs})")
    for name in failed:
        print(f"  FAILED  {name}")
    print("results are in results/figures and results/tables")
    return 1 if failed else 0
