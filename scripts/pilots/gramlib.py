import json

import numpy as np
import pandas as pd

from attrition.evaluate import auc

import os

SUF = os.environ.get("GSUF", "")
G = np.load(f"artifacts/logs/gram1231{SUF}.npz", allow_pickle=False)
H, b, Ht, names = G["H"], G["b"], G["Ht"], [str(n) for n in G["names"]]
Y = np.load("artifacts/logs/y1231.npz")
y, f = Y["y"], Y["f"]
X = np.load(f"artifacts/logs/X1231{SUF}.npy", mmap_mode="r")
Xt = np.load(f"artifacts/logs/Xt1231{SUF}.npy", mmap_mode="r")
P = X.shape[1]
rows = [np.flatnonzero(f == k) for k in range(5)]


def solve(ix, C, folds):
    j = np.r_[ix, P]
    A = C * H[folds].sum(0)[np.ix_(j, j)]
    A[np.arange(len(ix)), np.arange(len(ix))] += 1
    s = np.linalg.solve(A, C * b[folds].sum(0)[j])
    w = np.zeros(P + 1)
    w[j] = s
    return w


XF = [np.asarray(X[r]) for r in rows]


def nested(ix, C):
    p = np.zeros(len(y))
    for k in range(5):
        w = solve(ix, C, [i for i in range(5) if i != k])
        p[rows[k]] = XF[k] @ w[:P].astype(np.float32) + w[P]
    return p


def test(ix, C):
    w = solve(ix, C, [0, 1, 2, 3, 4])
    return Xt @ w[:P].astype(np.float32) + w[P]


def folds_auc(p):
    return np.array([auc(y[r], p[r]) for r in rows])


def eauc(z, s):
    q = 1 / (1 + np.exp(-z))
    q = q[np.argsort(s)]
    neg = np.cumsum(1 - q) - 0.5 * (1 - q)
    return float((q * neg).sum() / (q.sum() * (1 - q).sum()))


n18 = sum(1 for n in names if n.startswith("X") or n.startswith("E"))
B18 = np.arange(n18)
_m = pd.read_csv("data/external/banks/sweep1226/dariushafshar/members.csv").set_index("name")["source_dataset"].to_dict()


def publisher(n):
    if n.startswith("Xsb_"):
        s = _m.get(n[4:], "?")
        return s.split("/")[0]
    return {"Xam": "amanatar", "Xdim": "dimitriostsiakoulias", "Xzt": "superduperspacezebra", "Xzb": "superduperspacezebra",
            "Xgf": "superduperspacezebra", "Xqiu": "qiuqiuh", "Xvd": "vedant26s"}.get(n.split("_")[0], "own" if n[0] == "E" else n.split("_")[0])
