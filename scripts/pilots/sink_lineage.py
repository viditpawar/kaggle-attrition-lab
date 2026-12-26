"""Lineage stats (T037 detector, base = B0015 OOF) for the kitchen-sink members, with folds_check category."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import cv, ensemble

sys.stdout.reconfigure(encoding="utf-8")
SB = Path("data/external/banks/sweep1226/dariushafshar")
names = Path("artifacts/logs/kitchen_sink_members.txt").read_text().split()
m = pd.read_csv(SB / "members.csv").set_index("name")
oof, _ = ensemble.load(["B0015"])
ids = oof["id"]
f42, f7 = oof["fold"].to_numpy(), cv.load_folds("skf_k5_s7", ids)
f10 = cv.load_folds("skf_k10_s42", ids)
base = ensemble._logit(oof["B0015"].to_numpy())


def stat(r, f):
    r = r - r.mean()
    ks = np.unique(f)
    mm = np.array([r[f == k].mean() for k in ks]); n = np.array([(f == k).sum() for k in ks])
    return float((n * mm**2).sum() / (len(ks) - 1) / r.var())


rows = []
for n in names:
    z = np.load(SB / "oof" / f"{n}.npy").astype(np.float64)
    if z.min() >= 0 and z.max() <= 1:
        z = ensemble._logit(z)
    r = z - base
    rows.append((n, m.loc[n, "folds_check"][:12], stat(r, f42), stat(r, f7), stat(r, f10)))
d = pd.DataFrame(rows, columns=["name", "check", "F42", "F7", "F10"])
d["ratio"] = d.F42 / d.F7.clip(lower=1e-9)
d.to_csv("artifacts/logs/sink_lineage.csv", index=False)
print(d.groupby("check")["ratio"].describe().round(1))
print(d.sort_values("ratio").head(15).round(2).to_string())
