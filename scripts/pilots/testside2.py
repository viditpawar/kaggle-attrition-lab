"""T041: scale-profiled version. L*(m) = max_{a,b} { b*cov(y,m)_oof + mean(y)*(...) - E_test log(1+e^{a+b m}) }; AUC-invariant to scale.
Errors: jackknife over 20 chunks of OOF and test rows. Validated against the known public deltas of old runs."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403


def prof(Eym, ybar, m, wt=None):
    """max over a,b of a*ybar + b*Eym - mean softplus(a+b*m) (3 Newton steps from a=0,b=1)."""
    a, b = 0.0, 1.0
    for _ in range(4):
        q = 1 / (1 + np.exp(-(a + b * m)))
        s = q * (1 - q)
        g = np.array([ybar - q.mean(), Eym - (q * m).mean()])
        H = np.array([[s.mean(), (s * m).mean()], [(s * m).mean(), (s * m * m).mean()]])
        st = np.linalg.solve(H, g)
        a, b = a + st[0], b + st[1]
    return a * ybar + b * Eym - np.logaddexp(0, a + b * m).mean(), b


rng = np.random.default_rng(0)
co, ct = rng.integers(0, 20, len(y)), rng.integers(0, 20, Xt.shape[0])


def est(p1, p0, t1, t0):
    def one(so, st):
        yb = y[so].mean()
        return prof((y[so] * p1[so]).mean(), yb, t1[st])[0] - prof((y[so] * p0[so]).mean(), yb, t0[st])[0]
    A = slice(None)
    full = one(A, A)
    jo = np.array([one(co != c, A) for c in range(20)])
    jt = np.array([one(A, ct != c) for c in range(20)])
    v = 19 / 20 * (((jo - jo.mean()) ** 2).sum() + ((jt - jt.mean()) ** 2).sum())
    yb = y.mean()
    oo = prof((y * p1).mean(), yb, p1)[0] - prof((y * p0).mean(), yb, p0)[0]
    return full, np.sqrt(v), oo


if __name__ == "__main__":
    c = np.load("artifacts/logs/cands1231.npz")
    keys = [k[:-2] for k in c.files if k.endswith("|o")]
    pub = {"B0001": .83824, "B0002": .83870, "B0004": .83884, "B0007": .83884, "B0015": .83893, "B0018": .83889}
    ref = "B0003"
    p0, t0 = c[ref + "|o"], c[ref + "|t"]
    a0 = auc(y, p0)
    kap = 1.1
    print(f"{'vs ' + ref:<14} dCV  k*oofLL | est dTEST ± se | public")
    for k in keys:
        if k == ref or k.endswith("C0.01") or k.startswith("B3set"):
            continue
        e, s, oo = est(c[k + "|o"], p0, c[k + "|t"], t0)
        print(f"{k:<14} {(auc(y, c[k + '|o'])-a0)*1e6:+5.0f} {oo*kap*1e6:+5.0f} | {e*kap*1e6:+5.0f} ± {s*kap*1e6:3.0f} | {'' if k not in pub else round((pub[k]-.83888)*1e6)}", flush=True)
