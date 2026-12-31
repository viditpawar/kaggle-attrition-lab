"""T041: exact quadratic (IRLS) sufficient statistics per fold at the +50 solution, so any member subset / C solves in milliseconds."""
import time

import numpy as np

t0 = time.time()
d = np.load("artifacts/logs/z18.npz", allow_pickle=False)
e = np.load("artifacts/logs/xnew1231.npz", allow_pickle=False)
T = np.load("artifacts/logs/tiers1231.npz")
X = np.hstack([d["Z"], e["A"], e["B"]])
Xt = np.hstack([d["Zt"], e["At"], e["Bt"]])
y, f = d["y"].astype(np.float64), d["f"]
mu = X.mean(0)
X -= mu
Xt -= mu
w = T["+50_w"]


def stats(X, m, yy=None):
    q = 1 / (1 + np.exp(-m))
    s = np.maximum(q * (1 - q), 1e-9)
    X1 = np.c_[X, np.ones(len(X), np.float32)]
    H = np.zeros((X1.shape[1],) * 2)
    b = np.zeros(X1.shape[1])
    for a in range(0, len(X), 50_000):
        Xa = X1[a:a + 50_000].astype(np.float64)
        sa = s[a:a + 50_000]
        H += (Xa * sa[:, None]).T @ Xa
        if yy is not None:
            b += Xa.T @ (sa * m[a:a + 50_000] + yy[a:a + 50_000] - q[a:a + 50_000])
    return H, b


m = X @ w[:-1] + w[-1]
Hs, bs = [], []
for k in range(5):
    H, b = stats(X[f == k], m[f == k], y[f == k])
    Hs.append(H)
    bs.append(b)
Ht, _ = stats(Xt, Xt @ w[:-1] + w[-1])
names = np.r_[d["runs"], ["NEW_383_resmlp", "NEW_383_tabm"], ["S3_" + g for g in e["got"]]]
np.savez("artifacts/logs/gram1231.npz", H=np.array(Hs), b=np.array(bs), Ht=Ht, names=names, w=w)
np.save("artifacts/logs/X1231.npy", X)
np.save("artifacts/logs/Xt1231.npy", Xt)
np.savez("artifacts/logs/y1231.npz", y=y, f=f, f7=d["f7"], id=d["id"], tid=d["tid"])
print("done", X.shape, round(time.time() - t0), "s")
