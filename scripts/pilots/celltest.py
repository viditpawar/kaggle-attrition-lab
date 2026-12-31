"""T041 leak test 2. For feature value v and fold k: D = mean(member - stack) on rows (v,k); c_own = mean(y - p) on the same rows;
c_oth = mean(y - p) on rows with v in the other folds. An honest fold-k model never saw fold-k labels, so b_own ~ 0; b_oth > 0 (trained
on them). Target leakage (e.g. encodings fitted on all rows) gives b_own > 0. p = nested B0018 without amanatar."""
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from gramlib import *  # noqa: E402,F403

ds = data.load(with_original=False).train.set_index("id").loc[Y["id"]]
feats = [c for c in ds.columns if c != "attrition"]
pub = np.array([publisher(n) for n in names])
ref = nested(B18[pub[B18] != "amanatar"], 0.003)
q = 1 / (1 + np.exp(-ref))
e = (y - q)
rs = (ref - ref.mean()) / ref.std()
M = np.concatenate(XF)[np.argsort(np.concatenate(rows))]  # row order
# residual of each member on the reference stack
beta = (M.T @ rs.astype(np.float32)) / len(y)
M -= rs[:, None].astype(np.float32) * beta[None, :]
M /= M.std(0)
A = np.zeros((P, 2, 2))
B = np.zeros((P, 2))
S2 = np.zeros(P)
ncell = 0
for c in feats:
    v = ds[c].astype("category").cat.codes.to_numpy().astype(np.int64)
    nv = v.max() + 1
    if nv < 20:
        continue
    cell = v * 5 + f.astype(np.int64)
    W = sp.csr_matrix((np.ones(len(y), np.float32), (cell, np.arange(len(y)))), shape=(nv * 5, len(y)))
    n = np.asarray(W.sum(1)).ravel()
    D = W @ M
    es = np.bincount(cell, e, nv * 5)
    tot, nt = np.repeat(np.bincount(v, e, nv), 5), np.repeat(np.bincount(v, minlength=nv), 5)
    ok = (n > 0) & (nt - n > 0)
    D = D[ok] / n[ok, None]
    own, oth = es[ok] / n[ok], (tot - es)[ok] / (nt - n)[ok]
    U = np.c_[own, oth]
    w = n[ok]
    A += ((U * w[:, None]).T @ U)[None]
    B += (D * w[:, None]).T @ U
    S2 += (D**2 * w[:, None]).sum(0)
    ncell += ok.sum()
    print(c, nv, end="; ")
b = np.array([np.linalg.solve(A[j], B[j]) for j in range(P)])
s2 = (S2 - (b * B).sum(1)) / ncell
t = b / np.sqrt(s2[:, None] * np.array([np.diag(np.linalg.inv(A[j])) for j in range(P)]))
print("\ncells", ncell)
out = pd.DataFrame({"m": names, "pub": pub, "b_own": b[:, 0], "t_own": t[:, 0], "b_oth": b[:, 1], "t_oth": t[:, 1]})
out["ratio"] = out.b_own / out.b_oth.abs()
out.to_csv("artifacts/logs/celltest.csv", index=False)
pd.set_option("display.width", 200)
print(out.groupby("pub")[["b_own", "t_own", "b_oth", "t_oth"]].agg(["median", "max"]).round(3).to_string())
print(out[out["pub"] == "amanatar"].sort_values("t_own").round(3).to_string())
print(out[out["pub"] != "amanatar"].sort_values("t_own", ascending=False).head(12).round(3).to_string())
