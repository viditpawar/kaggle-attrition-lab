"""Probe: B0015 members + ALL remaining eligible super-bank members (no per-member selection), strong L2.
Eligible = members.csv excluded_because empty, folds_check exact/assumed, no stack/blend/meta words, not a near-duplicate
(|r| > 0.9995 on OOF logits) of a B0015 member or of an earlier candidate. Nested logit on skf_k5_s42, C grid."""
import json
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

sys.stdout.reconfigure(encoding="utf-8")
SB = Path("data/external/banks/sweep1226/dariushafshar")
SKIP = ("stack", "blend", "meta", "submission", "ensemble")
runs = [json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8") if '"B0015"' in l][-1]["runs"]
oof, _ = ensemble.load(runs)
y, f = oof["attrition"].to_numpy(), oof["fold"].to_numpy()
Z = ensemble._logit(oof[runs].to_numpy())
del oof
m = pd.read_csv(SB / "members.csv")
CHECKS = tuple(os.environ.get("SINK_CHECK", "exact,assumed").split(","))
ok = m["excluded_because"].isna() & m["folds_check"].str.startswith(CHECKS)
ok &= ~m["name"].str.contains(os.environ.get("SINK_EXCL", "pure_nested"), regex=True)
ok &= ~m["name"].str.contains("|".join(SKIP))
have = {r[4:] for r in runs if r.startswith("Xsb_")}
cand = [n for n in m.loc[ok, "name"] if n not in have and (SB / "oof" / f"{n}.npy").exists()]
Zs = (Z - Z.mean(0)) / Z.std(0)
new, names = [], []
for n in cand:
    z = np.load(SB / "oof" / f"{n}.npy").astype(np.float64)
    if z.min() >= 0 and z.max() <= 1:
        z = ensemble._logit(z)
    zs = (z - z.mean()) / z.std()
    r = np.abs(Zs.T @ zs / len(zs)).max()
    if new:
        r = max(r, np.abs(np.column_stack(new).T @ zs / len(zs)).max())
    if r < 0.9995:
        new.append(zs); names.append(n)
print(f"candidates {len(cand)}, kept after dedup {len(names)}", flush=True)
del Zs
Znew = np.column_stack([np.load(SB / "oof" / f"{n}.npy").astype(np.float64) for n in names])
for j in range(Znew.shape[1]):
    if Znew[:, j].min() >= 0 and Znew[:, j].max() <= 1:
        Znew[:, j] = ensemble._logit(Znew[:, j])
del new
X = np.hstack([Z, Znew]); del Znew


def nested(X, C):
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        p[~tr] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[~tr])
    return p, [evaluate.auc(y[f == k], p[f == k]) for k in range(5)]


Path(f"artifacts/logs/kitchen_sink_members{os.environ.get('SINK_TAG', '')}.txt").write_text("\n".join(names))
b, bf = nested(Z, 0.003)
print(f"B0015 recheck {evaluate.auc(y, b):.7f}", flush=True)
for C in [float(c) for c in (sys.argv[1:] or ["0.003", "0.001"])]:
    p, pf = nested(X, C)
    d = np.array(pf) - np.array(bf)
    print(f"sink C={C}: {evaluate.auc(y, p):.7f} d={evaluate.auc(y, p) - evaluate.auc(y, b):+.2e} folds>0 {(d > 0).sum()}/5 "
          f"{np.round(d * 1e5, 1)}e-5", flush=True)
Path(f"artifacts/logs/kitchen_sink_members{os.environ.get('SINK_TAG', '')}.txt").write_text("\n".join(names))
