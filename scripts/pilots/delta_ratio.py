"""Leakage proxy at stack level: d = logit(new stack) - logit(old stack). Label leakage in the added members' OOF makes
sd(d_oof) / sd(d_test) larger than for honest additions (test d carries no label information)."""
import sys

import numpy as np

from attrition import ensemble

sys.stdout.reconfigure(encoding="utf-8")
pairs = [p.split("-") for p in sys.argv[1:]]
for new, old in pairs:
    o, t = ensemble.load([new, old])
    do = ensemble._logit(o[new].to_numpy()) - ensemble._logit(o[old].to_numpy())
    dt = ensemble._logit(t[new].to_numpy()) - ensemble._logit(t[old].to_numpy())
    print(f"{new}-{old}: sd_oof {do.std():.5f} sd_test {dt.std():.5f} ratio {do.std() / dt.std():.3f}")
