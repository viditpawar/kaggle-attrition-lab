"""T041: amanatar-free candidates + expected best-of-two private AUC. Truth on test = clean stack + a*d_fold-mixed + c*d_383 with uncertain a, c
(a ~ N(.5,.4): copy test and the public ablation; c: 30% ~0, else N(.9,.3)), Bernoulli labels, random 80% private rows."""
import sys
from itertools import combinations

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, "scripts/pilots")
from clean2 import *  # noqa: E402,F403


def nnsolve(ix, C, folds):
    """logistic stack (quadratic form) with non-negative weights, intercept free"""
    j = np.r_[ix, P]
    A, bb = C * H[folds].sum(0)[np.ix_(j, j)], C * b[folds].sum(0)[j]
    A[np.arange(len(ix)), np.arange(len(ix))] += 1
    a, h, d = A[:-1, :-1], A[:-1, -1], A[-1, -1]
    S, r = a - np.outer(h, h) / d, bb[:-1] - h * bb[-1] / d
    L = np.linalg.cholesky(S)
    x, _ = nnls(L.T, np.linalg.solve(L, r), maxiter=20000)
    w = np.zeros(P + 1)
    w[ix], w[P] = x, (bb[-1] - h @ x) / d
    return w


def nn(ix, C):
    p = np.zeros(len(y))
    for k in range(5):
        w = nnsolve(ix, C, [q for q in range(5) if q != k])
        p[rows[k]] = XF[k] @ w[:P].astype(np.float32) + w[P]
    w = nnsolve(ix, C, [0, 1, 2, 3, 4])
    return p, Xt @ w[:P].astype(np.float32) + w[P]


c3, k3 = np.r_[core, n383], np.r_[clean, n383]
O, TT = {}, {}
for lab, ix, C in (("core", core, .003), ("clean", clean, .002), ("core+383", c3, .003), ("clean+383", k3, .002)):
    O[lab], TT[lab] = nested(ix, C), test(ix, C)
O["nn core+383"], TT["nn core+383"] = nn(c3, 1.0)
O["nn clean+383"], TT["nn clean+383"] = nn(k3, 1.0)
O["avg4"], TT["avg4"] = (np.mean([Q[k] for k in ("core", "clean", "core+383", "clean+383")], 0) for Q in (O, TT))
O["avg2"], TT["avg2"] = (np.mean([Q[k] for k in ("core+383", "clean+383")], 0) for Q in (O, TT))
O["avg2+nn"], TT["avg2+nn"] = (np.mean([Q[k] for k in ("core+383", "clean+383", "nn core+383", "nn clean+383")], 0) for Q in (O, TT))
cc = np.load("artifacts/logs/cands1231.npz")
for r in ("B0003", "B0015", "B0018"):
    O[r], TT[r] = cc[r + "|o"], cc[r + "|t"]
K = list(O)
ref = folds_auc(O["B0015"])
for k in K:
    print(f"{k:<13} CV {auc(y, O[k]):.6f} vs B0015 {np.round((folds_auc(O[k])-ref)*1e6).astype(int)} test corr avg2 {np.corrcoef(TT[k], TT['avg2'])[0,1]:.5f} sd {TT[k].std():.4f}", flush=True)
np.savez("artifacts/logs/final1231.npz", **{f"{k}|o": O[k] for k in K}, **{f"{k}|t": TT[k] for k in K})
rng = np.random.default_rng(1)
dfm, d3 = TT["core"] - TT["clean"], TT["clean+383"] - TT["clean"]
R = []
for s in range(90):
    a = rng.normal(.5, .4)
    c = 0.0 if rng.random() < .3 else rng.normal(.9, .3)
    q = 1 / (1 + np.exp(-(TT["clean"] + a * dfm + c * d3)))
    m = rng.random(len(q)) < .8
    yy = rng.random(m.sum()) < q[m]
    R.append([auc(yy, TT[k][m]) for k in K])
R = np.array(R)
D = (R - R[:, [K.index("clean")]]) * 1e6
print("\nmean private vs clean (e-6):", {k: (round(D[:, j].mean()), round(D[:, j].std())) for j, k in enumerate(K)})
pr = sorted(((np.maximum(D[:, x], D[:, z]).mean(), K[x], K[z]) for x, z in combinations(range(len(K)), 2)), reverse=True)
for v, x, z in pr[:10]:
    print(f"best-of-two {v:5.1f}  {x} | {z}")
