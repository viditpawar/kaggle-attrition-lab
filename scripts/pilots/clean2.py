"""T041: tiers of amanatar-free stacks (GSUF=c)."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403

pub = np.array([publisher(n) for n in names])
FMK = ("our10", "sametsssx_fo10", "fieldllr", "clean_glm94", "Xgf_", "10f1s", "10f3s", "5f5s", "5f3s", "5f6s")
fm = np.array([any(k in n for k in FMK) for n in names])
am = pub == "amanatar"
i = {n: j for j, n in enumerate(names)}
core = np.array([j for j in B18 if not am[j]])
clean = np.array([j for j in core if not fm[j]])
n383 = [i["NEW_383_resmlp"], i["NEW_383_tabm"]]
hal = [i["NEW_halnet"], i["NEW_halnet_g"]]
nx = [i["S3_next2060/base_oof:gpt2"], i["S3_next2060/base_oof:gentf_random"], i["S3_next2060/base_oof:gentf_fixed_bag4"]]
s3 = np.array([j for j, n in enumerate(names) if n.startswith("S3_") and not fm[j] and "superduper" not in n and "subodh" not in n])
print("core", len(core), "clean", len(clean), "fold-mixed", fm[B18].sum(), "s3 clean", len(s3))
T = {"core": core, "core+383": np.r_[core, n383], "core+383+hal": np.r_[core, n383, hal], "core+383+hal+nx": np.r_[core, n383, hal, nx],
     "clean": clean, "clean+383": np.r_[clean, n383], "clean+hal": np.r_[clean, hal], "clean+nx": np.r_[clean, nx],
     "clean+383+hal": np.r_[clean, n383, hal], "clean+383+hal+nx": np.r_[clean, n383, hal, nx], "clean+383+hal+s3": np.r_[clean, n383, hal, s3]}
if __name__ == "__main__":
    b15 = np.load("artifacts/logs/cands1231.npz")["B0015|o"]
    print("B0015", round(auc(y, b15), 6))
    base = {}
    for k, ix in T.items():
        r = []
        for C in (0.001, 0.003, 0.01, 0.03):
            p = nested(ix, C)
            fa = folds_auc(p)
            r.append(f"{auc(y, p):.6f}")
            if C == 0.003:
                g = k.split("+")[0]
                base.setdefault(g, fa)
                d = np.round((fa - base[g]) * 1e6).astype(int)
        print(f"{k:<20} n={len(ix):<4} C .001/.003/.01/.03: {' '.join(r)}  folds vs {g}@.003 {d}", flush=True)
