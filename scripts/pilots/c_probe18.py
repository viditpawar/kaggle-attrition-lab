"""B0018 members: does the optimal L2 move with 305 members? Raw-logit C grid + standardized-logit variant (nested, s42)."""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

sys.stdout.reconfigure(encoding="utf-8")
runs = [json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8") if '"B0018"' in l][-1]["runs"]
oof, _ = ensemble.load(runs)
y, f = oof["attrition"].to_numpy(), oof["fold"].to_numpy()
Z = ensemble._logit(oof[runs].to_numpy()); del oof
ref = None
for tag, C, std in [("raw", 0.003, False), ("raw", 0.002, False), ("raw", 0.005, False), ("std", 0.001, True), ("std", 0.0003, True)]:
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        X = Z
        if std:
            mu, sd = Z[tr].mean(0), Z[tr].std(0)
            X = (Z - mu) / sd
        p[~tr] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[~tr])
    fa = np.array([evaluate.auc(y[f == k], p[f == k]) for k in range(5)])
    if ref is None:
        ref = fa
    print(f"{tag} C={C}: {evaluate.auc(y, p):.7f} folds vs raw0.003 {np.round((fa - ref) * 1e5, 1)}e-5", flush=True)
