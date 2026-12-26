"""Selection-aware L2 choice for the B0013 member set: for each outer fold k choose C by inner nested CV on the other
4 folds, refit on those 4 with the chosen C, score fold k. Compares with fixed C=0.01 (B0013)."""
import json
import sys

import numpy as np

from attrition import ensemble, evaluate

sys.stdout.reconfigure(encoding="utf-8")
GRID = [0.01, 0.003, 0.001, 0.0003]
runs = [json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8") if '"B0013"' in l][-1]["runs"]
oof, _ = ensemble.load(runs)
X, y, f = oof[runs].to_numpy(), oof["attrition"].to_numpy(), oof["fold"].to_numpy()
sel, fixed = np.zeros(len(y)), np.zeros(len(y))
for k in range(5):
    tr = f != k
    inner = {C: ensemble._nested_cv(X[tr], y[tr], f[tr], "logit", C)[2] for C in GRID}
    best = max(inner, key=inner.get)
    sel[f == k] = ensemble.Blender("logit", best).fit(X[tr], y[tr]).predict(X[f == k])
    fixed[f == k] = ensemble.Blender("logit", 0.01).fit(X[tr], y[tr]).predict(X[f == k])
    d = evaluate.auc(y[f == k], sel[f == k]) - evaluate.auc(y[f == k], fixed[f == k])
    print(f"fold {k}: inner {', '.join(f'{c}:{v:.6f}' for c, v in inner.items())} -> C={best}  d_vs_0.01={d:+.2e}", flush=True)
print(f"selection-aware AUC {evaluate.auc(y, sel):.7f} vs fixed C=0.01 {evaluate.auc(y, fixed):.7f}")
