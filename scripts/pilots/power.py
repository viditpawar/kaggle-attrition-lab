"""T041: power of a public-LB test of the amanatar direction. Real: public delta ~ OOF delta shrunk to test spread. Leak: labels independent of the
increment given the clean stack, so delta = pure loss. SDs from random 59,973-row subsets."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403

c = np.load("artifacts/logs/cands1231.npz")
rng = np.random.default_rng(0)
nt = Xt.shape[0]
for F_, A_ in (("B20_C0.1", "B20-am_C0.003"), ("B20_C0.03", "B20-am_C0.003"), ("B20_C0.003", "B20-am_C0.003"), ("B0018", "B0015"), ("B20-am_C0.003", "B0015"), ("B20-am_C0.003", "B0003")):
    po, pa, to, ta = c[F_ + "|o"], c[A_ + "|o"], c[F_ + "|t"], c[A_ + "|t"]
    act = auc(y, po) - auc(y, pa)
    io = eauc(po, po) - eauc(po, pa)
    leak = eauc(ta, to) - eauc(ta, ta)  # truth = clean stack: loss from adding the direction on test
    full_t = eauc(to, to) - eauc(to, ta)
    slope = (act / io + 1) / 2
    real = full_t * (2 * min(slope, 1.3) - 1)
    sims = {}
    for lab, z in (("real", to), ("leak", ta)):
        q = 1 / (1 + np.exp(-z))
        r = []
        for _ in range(120):
            i = rng.choice(nt, 59973, replace=False)
            yy = rng.random(59973) < q[i]
            r.append(auc(yy, to[i]) - auc(yy, ta[i]))
        sims[lab] = (np.mean(r), np.std(r))
    print(f"{F_} - {A_}: CV {act*1e6:+.0f} | public if real {sims['real'][0]*1e6:+.0f}±{sims['real'][1]*1e6:.0f} (slope-adj {real*1e6:+.0f}) "
          f"| if leak {sims['leak'][0]*1e6:+.0f}±{sims['leak'][1]*1e6:.0f} (exact {leak*1e6:+.0f})", flush=True)
