"""T041: candidate table: CV, DeLong/fold wins vs B0018 and B0015, implied test gain, increment spread ratio, second-split (s7 rows) check."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403
from attrition import evaluate  # noqa: E402

c = np.load("artifacts/logs/cands1231.npz")
f7 = Y["f7"]
for ref in ("B0018", "B0015"):
    p0, t0 = c[ref + "|o"], c[ref + "|t"]
    a0 = auc(y, p0)
    print(f"\nvs {ref} CV {a0:.6f}\n{'cand':<14} dCV  s42 folds          s7-rows>0 implOOF implTEST ratio sd_o/sd_t slope")
    for k in ["B18_C0.003", "B18_C0.01", "B18_C0.03", "B18_C0.1", "B20_C0.003", "B20_C0.01", "B20_C0.03", "B20_C0.1", "B20_C1.0", "B20-am_C0.003", "B20-am_C0.01"]:
        p, t = c[k + "|o"], c[k + "|t"]
        d, dt = p - p0, t - t0
        io, it = eauc(p, p) - eauc(p, p0), eauc(t, t) - eauc(t, t0)
        q = 1 / (1 + np.exp(-p0))
        d0 = d - d.mean()
        sl = (d0 * (y - q)).sum() / (d0**2 * q * (1 - q)).sum()
        w7 = sum(auc(y[f7 == j], p[f7 == j]) > auc(y[f7 == j], p0[f7 == j]) for j in range(5))
        print(f"{k:<14} {(auc(y, p)-a0)*1e6:+4.0f} {np.round((folds_auc(p)-folds_auc(p0))*1e6).astype(int)} {w7}/5 {io*1e6:5.0f} {it*1e6:5.0f}  {it/io:.2f}  {d.std()/dt.std():.2f}  {sl:.2f}", flush=True)
