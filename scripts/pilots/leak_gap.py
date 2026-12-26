"""Leakage proxy: for each member, correlation of its logit with the B0015 stack logit on OOF vs on test, and residual sd
ratio. Honest members behave alike on both; label leakage in an OOF lowers the OOF correlation relative to test."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import ensemble

sys.stdout.reconfigure(encoding="utf-8")
oof, test = ensemble.load(["B0015"])
bo, bt = ensemble._logit(oof["B0015"].to_numpy()), ensemble._logit(test["B0015"].to_numpy())


def lg(a):
    a = np.asarray(a, dtype=np.float64)
    return ensemble._logit(a) if (a.min() >= 0 and a.max() <= 1) else a


def row(name, zo, zt):
    co, ct = np.corrcoef(zo, bo)[0, 1], np.corrcoef(zt, bt)[0, 1]
    ro = np.std((zo - zo.mean()) / zo.std() - (bo - bo.mean()) / bo.std())
    rt = np.std((zt - zt.mean()) / zt.std() - (bt - bt.mean()) / bt.std())
    return name, co, ct, ro / rt


rows = []
runs = [json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8") if '"B0015"' in l][-1]["runs"]
mo, mt = ensemble.load(runs)
for r in runs:
    rows.append(("B15:" + r, *row(r, lg(mo[r]), lg(mt[r]))[1:]))
del mo, mt
A = Path("data/external/banks/sweep1226/amanatar")
for f in sorted(A.glob("oof_*.npy")):
    t = A / ("test_" + f.name[4:])
    if t.exists():
        rows.append(("AMA:" + f.stem[4:], *row(f.stem, lg(np.load(f)), lg(np.load(t)))[1:]))
d = pd.DataFrame(rows, columns=["name", "corr_oof", "corr_test", "resid_sd_ratio"])
d["gap"] = d.corr_test - d.corr_oof
d["grp"] = d.name.str.split(":").str[0] + d.name.str.contains("meta|v1[0-9]|v20|pure|_m[14]|comb|5f$").map({True: "-stacklike", False: ""})
d.to_csv("artifacts/logs/leak_gap.csv", index=False)
print(d.groupby("grp")[["gap", "resid_sd_ratio"]].describe().round(4).T.to_string())
print(d[d.name.str.startswith("AMA")].sort_values("resid_sd_ratio").round(4).to_string())
