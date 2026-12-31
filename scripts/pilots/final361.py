"""T041 final: controls for the 361v3 blend, DeLong, and the submission file B0025 = logit mean of B0023 and the standardized ABC_Equal stacks (rg + rl)."""
import sys

import numpy as np
import pandas as pd

sys.argv = ["x"]
src = open("scripts/pilots/blend361.py", encoding="utf-8").read().split("for r, (o, t_) in P.items():")[0]
exec(src)
from attrition import evaluate  # noqa: E402


def row(nm, po, pt, hi, ht):
    d, dt = hi - po, ht - pt
    m = lgb.train({"objective": "l2", "num_leaves": 63, "learning_rate": .1, "min_data_in_leaf": 100, "feature_fraction": .7, "verbose": -1, "num_threads": 12},
                  lgb.Dataset(np.column_stack(Xb + [pt]), dt / dt.std()), 150)
    c_ = m.predict(np.column_stack(Xa + [po])) * dt.std()
    q = 1 / (1 + np.exp(-po)); B = np.c_[np.ones(len(y)), po]
    e = d - c_; e = e - B @ np.linalg.lstsq(B, e, rcond=None)[0]
    v = (e**2 * q * (1 - q)).sum(); num = (e * (y - q)).sum(); a0 = auc(y, po)
    print(f"{nm:<26} gain {(auc(y, hi)-a0)*1e6:+4.0f} copy {(auc(y, po+c_)-a0)*1e6:+4.0f} leftover z {num/np.sqrt(v):5.1f} slope {num/v:5.2f} sdR {d.std()/dt.std():.3f} |d|test {dt.std():.4f}", flush=True)


C = np.load("artifacts/logs/cands1231.npz")
F = np.load("artifacts/logs/final1231.npz")
po, pt = P["B0023"]
o, t_ = sc["ABCeq"]
s = pt.std() / t_.std()
bo, bt = (po + (o - t_.mean()) * s + pt.mean()) / 2, (pt + (t_ - t_.mean()) * s + pt.mean()) / 2
row("NEW vs B0023", po, pt, bo, bt)
row("amanatar B0018 vs B0015", C["B0015|o"], C["B0015|t"], C["B0018|o"], C["B0018|t"])
row("honest B0007 vs B0003", C["B0003|o"], C["B0003|t"], C["B0007|o"], C["B0007|t"])
row("honest B0002 vs B0001", C["B0001|o"], C["B0001|t"], C["B0002|o"], C["B0002|t"])
fn = [getattr(evaluate, n) for n in dir(evaluate) if "delong" in n.lower()]
print([g.__name__ for g in fn])
try:
    print("DeLong", fn[0](y, bo, po))
except Exception as e:
    print("delong err", e)
print("w sens", [(w, round(auc(y, (1 - w) * po + w * (2 * bo - po)), 6)) for w in (.25, .5, .75)])
out = pd.Series(1 / (1 + np.exp(-bt)), index=tid).loc[ds.test["id"]]
df = pd.DataFrame({"id": out.index, "attrition": out.to_numpy()})
df.to_csv("submissions/B0025.csv", index=False)
k = pd.read_csv("submissions/B0025.csv"); r = pd.read_csv("submissions/B0023.csv")
print("file", k.shape, list(k.columns) == list(r.columns), (k.id == r.id).all(), k.isna().sum().sum(), k.attrition.min(), k.attrition.max(), "spearman B0023", round(k.attrition.corr(r.attrition, method="spearman"), 5))
np.savez("artifacts/logs/B0025.npz", o=bo, t=bt)
