"""T038 joint probe of the Dec-26 sweep winners (scout_1226.csv, add2 > THR, has test, not stacks) on top of a clean (B0010) and an
aggressive (B0008) base: outer-fold LR on [logit base, member logits] vs base alone. Members deduplicated (|corr| > 0.9999)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("BASE", "B0010")
import scout_banks as sb  # noqa: E402

from attrition import ensemble, evaluate  # noqa: E402

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
R = Path("data/external/banks/sweep1226")
sc = pd.read_csv("artifacts/logs/scout_1226.csv")
sc = sc[(sc.add2 > THR) & sc.has_test & (sc.bank != "amanatar") | (sc.bank.eq("amanatar") & False)]
sc = sc[(sc.add2 > THR) & sc.has_test].sort_values("add2", ascending=False)
meta = set(pd.read_csv(R / "amanatar/members.csv").query("family == 'meta_stack'").model)
sc = sc[~((sc.bank == "amanatar") & sc.member.isin(meta))]
dirs = {p.name: p for p in R.iterdir() if p.is_dir()}
dirs["S6E12-Dataset"] = R / "manmandeai/S6E12-Dataset"
cache, cols, names, tests = {}, [], [], []
for _, r in sc.iterrows():
    if r.bank not in cache:
        cache[r.bank] = sb.members(dirs[r.bank])
    p, t = cache[r.bank][r.member]
    z = ensemble._logit(np.clip(p, 1e-7, 1 - 1e-7))
    if any(abs(np.corrcoef(z, c)[0, 1]) > 0.9999 for c in cols):
        continue
    cols.append(z)
    names.append(f"{r.bank}:{r.member}")
print(len(names), "members:", ", ".join(names), flush=True)
pd.Series(names).to_csv("artifacts/logs/joint1226_members.csv", index=False)
for base_run in ("B0010", "B0008"):
    base, _ = ensemble.load([base_run])
    y, folds = base["attrition"].to_numpy(), base["fold"].to_numpy()
    zb = ensemble._logit(base[base_run].to_numpy())
    res = {}
    for label, M in (("base", zb[:, None]), ("+new", np.column_stack([zb, *cols]))):
        s = np.zeros(len(y))
        for k in range(5):
            tr = folds != k
            s[~tr] = LogisticRegression(C=1.0, max_iter=5000).fit(M[tr], y[tr]).decision_function(M[~tr])
        res[label] = (evaluate.auc(y, s), [evaluate.auc(y[folds == k], s[folds == k]) for k in range(5)])
    d = np.array(res["+new"][1]) - np.array(res["base"][1])
    print(f"{base_run}: base {res['base'][0]:.7f} -> +{len(cols)} {res['+new'][0]:.7f} (d {res['+new'][0] - res['base'][0]:+.7f}) folds {np.round(d, 7).tolist()}", flush=True)
