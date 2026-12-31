"""T041 probe: B0018 + new Dec-30 members (Anshuman #383 nets), + the 48 T040c members, at C=0.003. Saves nested OOF/test for reuse."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import cv, ensemble  # noqa: E402
from attrition.evaluate import auc  # noqa: E402

t0 = time.time()
reg = {}
import json  # noqa: E402

for x in open("experiments/registry.jsonl", encoding="utf-8"):
    r = json.loads(x)
    reg[r["run_id"]] = r
runs = reg["B0018"]["runs"]
o, t = ensemble.load(runs)
y, f = o["attrition"].to_numpy(), o["fold"].to_numpy()
f7 = cv.load_folds("skf_k5_s7", o["id"])
Z = ensemble._logit(o[runs].to_numpy()).astype(np.float32)
Zt = ensemble._logit(t[runs].to_numpy()).astype(np.float32)
np.savez("artifacts/logs/z18.npz", Z=Z, Zt=Zt, y=y, f=f, f7=f7, id=o["id"].to_numpy(), tid=t["id"].to_numpy(), runs=np.array(runs))
b18 = ensemble._logit(ensemble.load(["B0018"])[0]["B0018"].to_numpy())
print("loaded", Z.shape, round(time.time() - t0), "s", flush=True)
D = Path("data/external/banks/sweep1231/anshu383/r383")


def F(r, ff):
    r = r - r.mean()
    mm = np.array([r[ff == k].mean() for k in range(5)])
    return float((np.bincount(ff) * mm**2).sum() / 4 / r.var())


for m in ("383_clean_gam_offset_plr_swiglu_resmlp_3s", "383_clean_gam_offset_tabm_k16_3s"):
    a, b = np.load(D / f"{m}_oof.npy"), np.load(D / f"{m}_test.npy")
    print(m, "oof", a.min(), a.max(), a.mean(), "test", b.min(), b.max(), b.mean(), "auc", round(auc(y, a), 6))
    z = np.log(np.clip(a, 1e-7, None) / np.clip(1 - a, 1e-7, None)) if 0 <= a.min() and a.max() <= 1 else a
    c = [np.corrcoef(Z[:, j], z)[0, 1] for j in range(Z.shape[1])]
    print("  max corr", runs[int(np.argmax(c))], round(max(c), 5), "lineage", round(F(z - b18, f) / F(z - b18, f7), 1),
          "fold aucs", [round(auc(y[f == k], a[f == k]), 5) for k in range(5)], flush=True)
