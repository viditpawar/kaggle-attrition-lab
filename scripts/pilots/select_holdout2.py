"""T038 selection-optimism check for the Dec-26 sweep (non-stack members of scout_1226.csv with test preds), base B0008:
per-member per-fold 2-input add-one; select add-one > 1e-5 on folds A only; joint gain on unseen folds B (both directions)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
os.environ["BASE"] = "B0008"
import scout_banks as sb  # noqa: E402

from attrition import ensemble, evaluate  # noqa: E402

R = Path("data/external/banks/sweep1226")
sc = pd.read_csv("artifacts/logs/scout_1226.csv")
meta = set(pd.read_csv(R / "amanatar/members.csv").query("family == 'meta_stack'").model)
sc = sc[sc.has_test & ~((sc.bank == "amanatar") & sc.member.isin(meta))]
sc = sc[~sc.member.str.contains("pure_nonneg|pure_nested|pure_moe")]
dirs = {p.name: p for p in R.iterdir() if p.is_dir()}
dirs["S6E12-Dataset"] = R / "manmandeai/S6E12-Dataset"
base, _ = ensemble.load(["B0008"])
y, folds = base["attrition"].to_numpy(), base["fold"].to_numpy()
zb = ensemble._logit(base["B0008"].to_numpy())


def oof_scores(M):
    s = np.zeros(len(y))
    for k in range(5):
        tr = folds != k
        s[~tr] = LogisticRegression(C=1.0, max_iter=5000).fit(M[tr], y[tr]).decision_function(M[~tr])
    return s


bs = oof_scores(zb[:, None])
bf = np.array([evaluate.auc(y[folds == k], bs[folds == k]) for k in range(5)])
cache, Z, D = {}, [], []
for _, r in sc.iterrows():
    if r.bank not in cache:
        cache[r.bank] = sb.members(dirs[r.bank])
    z = ensemble._logit(np.clip(cache[r.bank][r.member][0], 1e-7, 1 - 1e-7))
    if any(abs(np.corrcoef(z, c)[0, 1]) > 0.9999 for c in Z):
        continue
    s = oof_scores(np.c_[zb, z])
    Z.append(z)
    D.append([evaluate.auc(y[folds == k], s[folds == k]) - bf[k] for k in range(5)])
D = np.array(D)
print(len(Z), "unique candidates", flush=True)
for A, B in (([0, 1, 2], [3, 4]), ([2, 3, 4], [0, 1])):
    pick = np.where(D[:, A].mean(axis=1) > 1e-5)[0]
    s = oof_scores(np.column_stack([zb, *[Z[i] for i in pick]]))
    g = [evaluate.auc(y[folds == k], s[folds == k]) - bf[k] for k in B]
    print(f"select on {A}: {len(pick)} members; joint gain on unseen folds {B}: {np.round(g, 7).tolist()} mean {np.mean(g):+.7f}", flush=True)
