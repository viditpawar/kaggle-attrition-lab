"""T032 selection-optimism check: per-member per-fold 2-input add-one (outer-fold LR on [logit B0003, member]) for every
fold-verified screened member; select members with add-one > THR on folds A only, then measure the joint stack gain on folds B
(never used for selection). Both directions: A={0,1,2}->B={3,4} and A={2,3,4}->B={0,1}."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

THR = 1e-5
R = Path("data/external/banks/sweep1214")
base, _ = ensemble.load(["B0003"])
y, folds = base["attrition"].to_numpy(), base["fold"].to_numpy()
zb = ensemble._logit(base["B0003"].to_numpy())
sc = pd.read_csv("artifacts/logs/scout_1214.csv")
sc = sc[sc.has_test & (sc.bank != "goodpjw2008")]


def load(bank, m):
    p = R / bank / "oof" / f"{m}.npy" if bank == "dariushafshar" else R / bank / f"{m}_oof.npy"
    if not p.exists():
        return None
    a = np.load(p, allow_pickle=False).astype(np.float64)
    return a if (a.min() < 0 or a.max() > 1) else ensemble._logit(np.clip(a, 1e-7, 1 - 1e-7))


def oof_scores(M):
    s = np.zeros(len(y))
    for k in range(5):
        tr = folds != k
        s[~tr] = LogisticRegression(C=1.0, max_iter=5000).fit(M[tr], y[tr]).decision_function(M[~tr])
    return s


base_s = oof_scores(zb[:, None])
base_f = np.array([evaluate.auc(y[folds == k], base_s[folds == k]) for k in range(5)])
Z, rows = [], []
for _, r in sc.iterrows():
    z = load(r.bank, r.member)
    if z is None or any(abs(np.corrcoef(z, c)[0, 1]) > 0.9999 for c in Z):
        continue
    s = oof_scores(np.c_[zb, z])
    Z.append(z)
    rows.append([evaluate.auc(y[folds == k], s[folds == k]) - base_f[k] for k in range(5)])
D = np.array(rows)
print(len(Z), "unique fold-verified members")
for A, B in (([0, 1, 2], [3, 4]), ([2, 3, 4], [0, 1])):
    pick = np.where(D[:, A].mean(axis=1) > THR)[0]
    s = oof_scores(np.column_stack([zb, *[Z[i] for i in pick]]))
    gain = [evaluate.auc(y[folds == k], s[folds == k]) - base_f[k] for k in B]
    print(f"select on {A} -> {len(pick)} members; joint gain on held-out folds {B}: {np.round(gain, 7).tolist()} mean {np.mean(gain):+.7f}")
    gainA = [evaluate.auc(y[folds == k], s[folds == k]) - base_f[k] for k in A]
    print(f"   (same stack on selection folds {A}: mean {np.mean(gainA):+.7f})")
