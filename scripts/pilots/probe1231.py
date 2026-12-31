"""T041: nested stacks at C=0.003 on float32 logits with a fast Newton solver; tiers = B0018, +383 (2), +48 other banks, +both.
Saves per-tier nested OOF logits and final test logits (artifacts/logs/tiers1231.npz)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import ensemble  # noqa: E402
from attrition.evaluate import auc  # noqa: E402

d = np.load("artifacts/logs/z18.npz", allow_pickle=False)
Z, Zt, y, f = d["Z"], d["Zt"], d["y"].astype(np.float64), d["f"]
ids, tid = d["id"], d["tid"]
D = Path("data/external/banks/sweep1231/anshu383/r383")
names = ["383_clean_gam_offset_plr_swiglu_resmlp_3s", "383_clean_gam_offset_tabm_k16_3s"]
A = np.column_stack([np.load(D / f"{m}_oof.npy") for m in names]).astype(np.float32) * 1.64  # put on logit scale (sd of the stack)
At = np.column_stack([np.load(D / f"{m}_test.npy") for m in names]).astype(np.float32) * 1.64
# member loaders of scout_banks without its slow module-level work
src = Path("scripts/pilots/scout_banks.py").read_text(encoding="utf-8")
ns = {"np": np, "ids": ids, "tid": tid, "SB_ONLY": None, "Path": Path}
import pandas as pd  # noqa: E402

ns["pd"] = pd
exec(src[src.index("def as_prob"):src.index("def main()")], ns)
want = Path("artifacts/logs/sink3_members.txt").read_text().split("\n")
B, Bt, got = [], [], []
for bank in dict.fromkeys(w.split("/")[0] for w in want):
    m = ns["members"](Path("data/external/banks/sweep1226") / bank)
    for w in want:
        if w.split("/", 1)[0] == bank:
            po, pt = m[w.split("/", 1)[1]]
            B.append(ensemble._logit(np.clip(po, 1e-7, 1 - 1e-7)).astype(np.float32))
            Bt.append(ensemble._logit(np.clip(pt, 1e-7, 1 - 1e-7)).astype(np.float32))
            got.append(w)
B, Bt = np.column_stack(B), np.column_stack(Bt)
assert len(got) == 48
Xall, Xtall = np.hstack([Z, A, B]), np.hstack([Zt, At, Bt])
del Z, B
np.savez("artifacts/logs/xnew1231.npz", A=A, At=At, B=Xall[:, -48:], Bt=Bt, got=np.array(got))
n0 = Zt.shape[1]
mu = Xall.mean(0)


def newton(X, yy, C, w=None, iters=12):
    """L2 logistic regression, sklearn objective: 0.5*w'w + C*sum(loss); intercept unpenalised."""
    p = X.shape[1]
    w = np.zeros(p + 1) if w is None else w.copy()
    for _ in range(iters):
        m = X @ w[:p].astype(np.float32) + w[p]
        q = 1 / (1 + np.exp(-m.astype(np.float64)))
        s = np.maximum(q * (1 - q), 1e-9)
        g = np.r_[X.T @ (q - yy).astype(np.float32), (q - yy).sum()] * C + np.r_[w[:p], 0]
        H = np.zeros((p + 1, p + 1))
        for a in range(0, len(X), 100_000):
            Xa, sa = X[a:a + 100_000], s[a:a + 100_000].astype(np.float32)
            XS = Xa * sa[:, None]
            H[:p, :p] += XS.T @ Xa
            c = XS.sum(0)
            H[:p, p] += c
            H[p, :p] += c
        H[p, p] = s.sum()
        H *= C
        H[np.arange(p), np.arange(p)] += 1
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-5:
            break
    return w


tiers = {"B18": np.arange(n0), "+383": np.arange(n0 + 2), "+48": np.r_[np.arange(n0), np.arange(n0 + 2, n0 + 50)], "+50": np.arange(n0 + 50)}
out = {}
Xall -= mu
Xtall -= mu
base = None
for name, ix in tiers.items():
    t0 = time.time()
    X = Xall[:, ix]
    full = newton(X, y, 0.003)
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        w = newton(X[tr], y[tr], 0.003, full)
        p[~tr] = X[~tr] @ w[:-1] + w[-1]
    fa = np.array([auc(y[f == k], p[f == k]) for k in range(5)])
    base = fa if base is None else base
    out[name + "_oof"], out[name + "_test"], out[name + "_w"] = p, Xtall[:, ix] @ full[:-1] + full[-1], full
    print(f"{name}: {auc(y, p):.7f} folds vs B18 {np.round((fa - base) * 1e5, 1)}e-5  {time.time() - t0:.0f}s", flush=True)
np.savez("artifacts/logs/tiers1231.npz", **out)
