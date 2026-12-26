"""T037: is zebra10 really 10-fold (StratifiedKFold(10, shuffle, 42))? Lineage F on s42 / s7 / k10 for our E0014 (5f), E0014 (10f)
and zebra10 members; plus stack swap E0014 -> E0014.skf_k10_s42 in B0004's set (meta-CV on s42)."""
import json
import sys

import numpy as np
import pandas as pd

from attrition import cv, ensemble, paths

reg = {json.loads(l)["run_id"]: json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8")}
runs = reg["B0004"]["runs"]
oof, _ = ensemble.load(runs + ["B0004"])
ids, y, f42 = oof["id"], oof["attrition"].to_numpy(), oof["fold"].to_numpy()
parts = {"s42": f42, "s7": cv.load_folds("skf_k5_s7", ids), "k10": cv.load_folds("skf_k10_s42", ids)}
base = ensemble._logit(oof["B0004"].to_numpy())


def col(run):
    return pd.read_parquet(paths.artifact_dir("oof") / f"{run}.parquet").set_index("id").loc[ids]["pred"].to_numpy()


def F(z, f):
    r = z - base
    r = r - r.mean()
    ks = np.unique(f)
    n = np.array([(f == k).sum() for k in ks])
    m = np.array([r[f == k].mean() for k in ks])
    return (n * m**2).sum() / (len(ks) - 1) / r.var()


for run in ["E0014", "E0014.skf_k10_s42"] + sys.argv[1:]:
    z = ensemble._logit(col(run))
    print(f"{run:45s} " + "  ".join(f"F_{k} {F(z, f):8.1f}" for k, f in parts.items()))
X = oof[runs].to_numpy()
_, fa0, a0 = ensemble._nested_cv(X, y, f42, "logit", 1.0)
X2 = X.copy()
X2[:, runs.index("E0014")] = col("E0014.skf_k10_s42")
_, fa, a = ensemble._nested_cv(X2, y, f42, "logit", 1.0)
print(f"B0004 {a0:.7f}; swap E0014 -> 10-fold twin {a:.7f} ({a - a0:+.7f}) folds {np.round(np.array(fa) - fa0, 7).tolist()}")
