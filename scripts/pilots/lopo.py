"""T041 leak test: leave one publisher out of B0018. Actual vs implied OOF gain and calibration slope of the increment.
A publisher whose OOF leaks labels should be an outlier: actual > implied, slope >> 1, low test/OOF spread ratio of the increment."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from collections import Counter  # noqa: E402

from gramlib import *  # noqa: E402,F403

C = 0.003
pub = np.array([publisher(names[i]) for i in B18])
full, ft = nested(B18, C), test(B18, C)
a0 = auc(y, full)
print("B18 quad", round(a0, 7), "groups", dict(Counter(pub)), flush=True)
print(f"{'publisher':<24}  n actual implOOF implTest  t/o  a-impl(sd)  slope sdOOF/sdTest folds>0")
rng = np.random.default_rng(0)


def row(lab, keep):
    p, t = nested(keep, C), test(keep, C)
    d, dt = full - p, ft - t
    io, it = eauc(full, full) - eauc(full, p), eauc(ft, ft) - eauc(ft, t)
    act = a0 - auc(y, p)
    q = 1 / (1 + np.exp(-p))
    d0 = d - d.mean()
    slope = (d0 * (y - q)).sum() / (d0**2 * q * (1 - q)).sum()
    se = 1 / np.sqrt((d0**2 * q * (1 - q)).sum())
    fw = (folds_auc(full) > folds_auc(p)).sum()
    print(f"{lab:<24} {len(B18) - len(keep):>3} {act*1e6:6.0f} {io*1e6:6.0f} {it*1e6:6.0f}  {it/io:.2f}  {(act-io)*1e6:+5.0f}   "
          f"{slope:.2f}±{se:.2f}  {d.std()/dt.std():.2f}  {fw}/5", flush=True)


for g, n in Counter(pub).most_common():
    row(g, B18[pub != g])
for s in range(5):
    drop = rng.choice(len(B18), 31, replace=False)
    row(f"random31_{s}", np.setdiff1d(B18, drop))
