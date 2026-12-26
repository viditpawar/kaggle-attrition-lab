"""How strong are amanatar's 40 base members ALONE under our nested logistic stacker (vs its reported pure stack 0.83812)?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

sys.stdout.reconfigure(encoding="utf-8")
A = Path("data/external/banks/sweep1226/amanatar")
o, _ = ensemble.load(["B0015"])
y, f = o["attrition"].to_numpy(), o["fold"].to_numpy()
m = pd.read_csv(A / "members.csv")
base = m.loc[m.family != "meta_stack", "model"].tolist()


def lg(a):
    a = a.astype(np.float64)
    return ensemble._logit(a) if a.min() >= 0 and a.max() <= 1 else a


X = np.column_stack([lg(np.load(A / f"oof_{n}.npy")) for n in base])
for C in (0.003, 0.03, 1.0):
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        p[~tr] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[~tr])
    print(f"amanatar {len(base)} base alone, C={C}: {evaluate.auc(y, p):.6f}", flush=True)
print("reported v20_pure", m.loc[m.model == "v20_pure", "oof_auc"].item(), "| B0015 (267 members)", round(evaluate.auc(y, o["B0015"]), 6))
