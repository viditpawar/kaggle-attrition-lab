"""T041 last check 2: fixed-weight blends of B0023, ABC_Equal (361v3) and the mean of the ten 375v2 arms."""
import glob

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from attrition import data
from attrition.evaluate import auc, delong_paired

ds = data.load(with_original=False)
Y = np.load("artifacts/logs/y1231.npz")
y, f, ids, tid = Y["y"], Y["f"], Y["id"], Y["tid"]
ro, rt = pd.Index(ds.train["id"]).get_indexer(ids), pd.Index(ds.test["id"]).get_indexer(tid)
B = np.load("artifacts/logs/B0025.npz")
bo, bt = B["o"], B["t"]
O, T = [], []
for p in sorted(glob.glob("data/external/banks/sweep1231/anshu375/375v2_*/*_oof.npy")):
    o, t = np.load(p).astype(float)[ro], np.load(p.replace("_oof", "_test")).astype(float)[rt]
    s = np.sort(t)
    # map to normal scores through the test distribution so OOF and test share one scale
    o = norm.ppf(np.clip((np.searchsorted(s, o) + .5) / (len(s) + 1), 1e-6, 1 - 1e-6))
    t = norm.ppf(rankdata(t) / (len(t) + 1))
    print(p.replace("\\", "/").split("/")[-1][6:-8], f"{auc(y, o):.6f} sd {o.std() / t.std():.3f}", flush=True)
    O.append(o)
    T.append(t)
o, t = np.mean(O, 0), np.mean(T, 0)
k = bt.std() / t.std()
no, nt = (o - t.mean()) * k + bt.mean(), (t - t.mean()) * k + bt.mean()
fa = lambda p: np.array([auc(y[f == j], p[f == j]) for j in range(5)])  # noqa: E731
print("375 mean", round(auc(y, o), 6), "B0025", round(auc(y, bo), 6), "corr", round(np.corrcoef(no, bo)[0, 1], 5))
for w in (1 / 3, .5):
    p = (1 - w) * bo + w * no
    d, dt = p - bo, w * (nt - bt)
    r = delong_paired(y, p, bo)
    print(f"w={w:.2f} auc {auc(y, p):.6f} delta {r['delta'] * 1e6:+.1f}e-6 p {r['p']:.3f} folds {np.round((fa(p) - fa(bo)) * 1e6).astype(int)} sdR {d.std() / dt.std():.3f}")
