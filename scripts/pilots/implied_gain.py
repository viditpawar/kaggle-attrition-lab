"""T041: label-free check of how much of a stack's CV gain carries to test.
Implied gain of new over old when p_new is treated as the true probability: E[AUC(new)] - E[AUC(old)], on OOF and on test.
Leakage in added members, or gain that fold-averaging already gives on test, makes the test value smaller than the OOF value."""
import sys

import numpy as np

from attrition import ensemble
from attrition.evaluate import auc


def eauc(p, s):
    """Expected AUC of score s when labels are Bernoulli(p)."""
    o = np.argsort(s, kind="stable")
    q = p[o]
    neg = np.cumsum(1 - q) - 0.5 * (1 - q)
    return float((q * neg).sum() / (q.sum() * (1 - q).sum()))


runs = ["B0001", "B0002", "B0003", "B0007", "B0008", "B0012", "B0013", "B0014", "B0015", "B0017", "B0018"]
o, t = ensemble.load(runs)
y = o["attrition"].to_numpy()
f = o["fold"].to_numpy()
print("run    oofAUC   selfAUC_oof selfAUC_test  diff(test-oof)  sd_logit oof/test")
for r in runs:
    a, b = o[r].to_numpy(), t[r].to_numpy()
    la, lb = ensemble._logit(a), ensemble._logit(b)
    print(f"{r} {auc(y, a):.6f} {eauc(a, a):.6f} {eauc(b, b):.6f} {eauc(b, b) - eauc(a, a):+.2e} {la.std():.4f}/{lb.std():.4f}")
print("\npair: actual OOF gain | implied OOF | implied test | test/oof")
P = [p.split("-") for p in sys.argv[1:]]
for n, m in P:
    a, a0, b, b0 = o[n].to_numpy(), o[m].to_numpy(), t[n].to_numpy(), t[m].to_numpy()
    g = auc(y, a) - auc(y, a0)
    io, it = eauc(a, a) - eauc(a, a0), eauc(b, b) - eauc(b, b0)
    # how much p_new explains beyond p_old in both directions
    print(f"{n}-{m}: {g:+.2e} | {io:.2e} | {it:.2e} | {it / io:.2f}")
