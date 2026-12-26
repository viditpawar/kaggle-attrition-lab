"""Probe: B0017 + ALL remaining base members of one bank (prefix layout oof_<m>.npy/test_<m>.npy, manifest with family),
excluding stack families, deduped at |r| < 0.9995 vs existing members and each other. Folds are checked bijectively."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

sys.stdout.reconfigure(encoding="utf-8")
SRC = Path(os.environ.get("SRC", "data/external/banks/sweep1226/amanatar"))
BASE = os.environ.get("BASE", "B0017")
runs = [json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8") if f'"{BASE}"' in l][-1]["runs"]
oof, _ = ensemble.load(runs)
y, f = oof["attrition"].to_numpy(), oof["fold"].to_numpy()
fb = np.load(SRC / "folds_5f_seed42.npy")
assert pd.crosstab(fb, f).to_numpy().astype(bool).sum() == 5, "bank folds not bijective with skf_k5_s42"
Z = ensemble._logit(oof[runs].to_numpy()); del oof
m = pd.read_csv(SRC / "members.csv")
cand = m.loc[m["family"] != "meta_stack", "model"].tolist()
Zs = (Z - Z.mean(0)) / Z.std(0)
keep, cols = [], []
for n in cand:
    z = np.load(SRC / f"oof_{n}.npy").astype(np.float64)
    if z.min() >= 0 and z.max() <= 1:
        z = ensemble._logit(z)
    zs = (z - z.mean()) / z.std()
    r = np.abs(Zs.T @ zs / len(zs)).max()
    if cols:
        r = max(r, np.abs(np.column_stack(cols).T @ zs / len(zs)).max())
    if r < 0.9995:
        keep.append(n); cols.append(zs)
print(f"candidates {len(cand)}, new after dedup {len(keep)}: {keep}", flush=True)
Path("artifacts/logs/sink2_members.txt").write_text("\n".join(keep))
del Zs
X = np.hstack([Z, np.column_stack([c for c in cols])]) if keep else Z


def nested(X, C):
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        p[~tr] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[~tr])
    return p, np.array([evaluate.auc(y[f == k], p[f == k]) for k in range(5)])


b, bf = nested(Z, 0.003)
p, pf = nested(X, 0.003)
d = pf - bf
print(f"{BASE} {evaluate.auc(y, b):.7f} -> +{len(keep)}: {evaluate.auc(y, p):.7f} d={evaluate.auc(y, p) - evaluate.auc(y, b):+.2e} "
      f"folds>0 {(d > 0).sum()}/5 {np.round(d * 1e5, 1)}e-5", flush=True)
