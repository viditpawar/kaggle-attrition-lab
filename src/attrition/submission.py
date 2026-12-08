"""Build and validate submission files. This module NEVER submits; submitting needs explicit user approval.

    uv run python -m attrition.submission build E0001          # -> submissions/E0001.csv (validated)
    uv run python -m attrition.submission validate submissions/E0001.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import ID, TARGET, paths


def validate(sub: pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    errs = []
    if list(sub.columns) != [ID, TARGET]:
        errs.append(f"columns must be {[ID, TARGET]}, got {list(sub.columns)}")
        return errs
    if len(sub) != len(sample):
        errs.append(f"row count {len(sub)} != sample {len(sample)}")
    if not sub[ID].is_unique:
        errs.append("duplicate ids")
    if set(sub[ID]) != set(sample[ID]):
        errs.append("id set differs from sample_submission")
    p = sub[TARGET].to_numpy(dtype=float)
    if np.isnan(p).any():
        errs.append("NaN predictions")
    if (p < 0).any() or (p > 1).any():
        errs.append("predictions outside [0, 1]")
    if np.unique(p).size < 2:
        errs.append("constant predictions")
    return errs


def build(run_id: str, out: Path | None = None) -> Path:
    preds = pd.read_parquet(paths.artifact_dir("test") / f"{run_id}.parquet")
    sample = pd.read_csv(paths.raw("sample_submission.csv"))
    sub = sample[[ID]].merge(preds, on=ID, how="left").rename(columns={"pred": TARGET})
    if errs := validate(sub, sample):
        raise ValueError("; ".join(errs))
    out = out or paths.SUBMISSIONS / f"{run_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("run_id")
    v = sub.add_parser("validate")
    v.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "build":
        print(f"wrote {build(a.run_id)} (validated). Submitting requires explicit user approval.")
    else:
        errs = validate(pd.read_csv(a.path), pd.read_csv(paths.raw("sample_submission.csv")))
        print("valid" if not errs else "\n".join(errs))
        sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
