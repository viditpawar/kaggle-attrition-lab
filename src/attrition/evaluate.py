"""Metrics and statistical comparison of runs.

    uv run python -m attrition.evaluate compare E0001 E0002    # paired DeLong + per-fold wins
    uv run python -m attrition.evaluate noise E0001 E0001.s43 E0001.s44
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from attrition import ID, TARGET, paths


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def fold_aucs(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> list[float]:
    return [auc(y[folds == f], p[folds == f]) for f in np.unique(folds)]


# ---- Fast paired DeLong (Sun & Xu, 2014) ----
def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def delong_paired(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """Two-sided test of AUC(p1) == AUC(p2) on the same rows. Returns delta = AUC1 - AUC2."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2]).astype(np.float64)
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([_midrank(r) for r in pos])
    ty = np.vstack([_midrank(r) for r in neg])
    tz = np.vstack([_midrank(r) for r in preds[:, np.r_[np.where(y)[0], np.where(~y)[0]]]])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    delta = aucs[0] - aucs[1]
    z = delta / np.sqrt(var) if var > 0 else 0.0
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": float(delta),
            "se": float(np.sqrt(max(var, 0))), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def load_oof(run_id: str) -> pd.DataFrame:
    return pd.read_parquet(paths.artifact_dir("oof") / f"{run_id}.parquet")


def compare(run_a: str, run_b: str) -> dict:
    """Is run_b better than run_a? Uses rows common to both OOFs."""
    a, b = load_oof(run_a), load_oof(run_b)
    m = a.merge(b, on=[ID, TARGET, "fold"], suffixes=("_a", "_b"))
    y, f = m[TARGET].to_numpy(), m["fold"].to_numpy()
    fa, fb = fold_aucs(y, m["pred_a"].to_numpy(), f), fold_aucs(y, m["pred_b"].to_numpy(), f)
    d = delong_paired(y, m["pred_b"].to_numpy(), m["pred_a"].to_numpy())
    wins = int(sum(x > z for x, z in zip(fb, fa, strict=True)))
    return {"a": run_a, "b": run_b, "auc_a": d["auc2"], "auc_b": d["auc1"], "delta": d["delta"],
            "delong_p": d["p"], "fold_wins_b": f"{wins}/{len(fa)}",
            "fold_deltas": [round(x - z, 6) for x, z in zip(fb, fa, strict=True)]}


def noise(run_ids: list[str]) -> dict:
    vals = []
    for r in run_ids:
        o = load_oof(r)
        vals.append(auc(o[TARGET].to_numpy(), o["pred"].to_numpy()))
    return {"runs": run_ids, "aucs": [round(v, 6) for v in vals], "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    n = sub.add_parser("noise")
    n.add_argument("runs", nargs="+")
    args = ap.parse_args()
    res = compare(args.a, args.b) if args.cmd == "compare" else noise(args.runs)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
