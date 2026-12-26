"""Probe: do GPT-2 per-field LLRs add signal on top of B0013? Outer-fold LR (skf_k5_s42)."""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding="utf-8")
b = pd.read_parquet("artifacts/oof/B0013.parquet")
assert (b["id"].to_numpy() == np.arange(len(b))).all()
f = pd.read_parquet("data/external/banks/sweep1226/vedant26s/gpt2_oof_by_field.parquet")
assert len(f) == len(b)
p = b["pred"].clip(1e-7, 1 - 1e-7).to_numpy()
lg = np.log(p / (1 - p))
y = b["attrition"].to_numpy(); fold = b["fold"].to_numpy()
F = f.to_numpy(dtype=float)
for C in [float(c) for c in (sys.argv[1:] or ["0.01", "0.1", "1"])]:
    X = np.column_stack([lg, F])
    base, new = [], []
    for k in range(5):
        tr, va = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        new.append(roc_auc_score(y[va], m.decision_function(sc.transform(X[va]))))
        base.append(roc_auc_score(y[va], lg[va]))
    d = np.array(new) - np.array(base)
    print(f"C={C}: mean d={d.mean():+.2e} folds>0={int((d>0).sum())}/5 per-fold={np.round(d*1e5,2)}e-5")
