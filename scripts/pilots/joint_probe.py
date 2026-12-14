"""T032 joint probe: do the screened bank winners add jointly to B0003? Outer-fold LR on [logit B0003, logits of winners]
(fit on folds != k, score fold k), vs B0003 alone. Candidates: scout_1214 rows with add2 > THR and test preds, npy-loadable."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
R = Path("data/external/banks/sweep1214")
base, _ = ensemble.load(["B0003"])
y, folds = base["attrition"].to_numpy(), base["fold"].to_numpy()
zb = ensemble._logit(base["B0003"].to_numpy())
sc = pd.read_csv("artifacts/logs/scout_1214.csv")
sc = sc[(sc.add2 > THR) & sc.has_test & (sc.bank != "goodpjw2008")]  # goodpjw2008 gtf_*: folds mismatched.sort_values("add2", ascending=False)


def path(bank, m):
    if bank == "dariushafshar":
        return R / bank / "oof" / f"{m}.npy"
    p = R / bank / f"{m}_oof.npy"
    return p if p.exists() else None


cols, names = [], []
for _, r in sc.iterrows():
    p = path(r.bank, r.member)
    if p is None:
        continue
    a = np.load(p, allow_pickle=False).astype(np.float64)
    z = a if (a.min() < 0 or a.max() > 1) else ensemble._logit(np.clip(a, 1e-7, 1 - 1e-7))
    if any(abs(np.corrcoef(z, c)[0, 1]) > 0.9999 for c in cols):
        continue  # duplicate of an already chosen member (super-bank copies)
    cols.append(z)
    names.append(f"{r.bank}:{r.member}")
X = np.column_stack([zb, *cols])
for label, M in (("B0003", X[:, :1]), (f"B0003+{len(cols)}", X)):
    s = np.zeros(len(y))
    for k in range(5):
        tr = folds != k
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(M[tr], y[tr])
        s[~tr] = lr.decision_function(M[~tr])
    fa = [evaluate.auc(y[folds == k], s[folds == k]) for k in range(5)]
    print(label, f"{evaluate.auc(y, s):.7f}", " ".join(f"{v:.6f}" for v in fa))
print(len(names), "members:", ", ".join(names))
