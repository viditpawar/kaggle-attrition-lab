"""T037 fold-lineage detector: a member trained on partition F has fold-specific models, so its OOF logit residual
(vs B0004's stack) carries per-fold offsets aligned with F. Statistic: between-fold variance ratio of mean residuals on our
skf_k5_s42 vs on skf_k5_s7 (a partition it is NOT aligned with if it is aligned with s42). Calibrated on known members."""
import json
import sys

import numpy as np
import pandas as pd

from attrition import cv, ensemble, paths

reg = {json.loads(l)["run_id"]: json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8")}
oof, _ = ensemble.load(["B0004"])
ids, y = oof["id"], oof["attrition"].to_numpy()
f42 = oof["fold"].to_numpy()
f7 = cv.load_folds("skf_k5_s7", ids)
base = ensemble._logit(oof["B0004"].to_numpy())


def stat(z, f):
    r = z - base
    r = r - r.mean()
    m = np.array([r[f == k].mean() for k in range(5)])
    n = np.array([(f == k).sum() for k in range(5)])
    return float((n * m**2).sum() / 4 / (r.var() / 1))  # F-like: between-fold MS / total variance


def member(run):
    o = pd.read_parquet(paths.artifact_dir("oof") / f"{run}.parquet").set_index("id").loc[ids]
    return ensemble._logit(o["pred"].to_numpy())


for run in sys.argv[1:]:
    z = member(run)
    a, b = stat(z, f42), stat(z, f7)
    print(f"{run:55s} F_s42 {a:9.2f}  F_s7 {b:9.2f}  ratio {a / max(b, 1e-9):8.2f}")
