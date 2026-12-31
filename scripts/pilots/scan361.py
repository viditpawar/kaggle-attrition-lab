"""T041 last check: single AUCs of the anshu 361v3 nets on our folds; writes artifacts/logs/an361.npz."""
import glob
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from sklearn.metrics import roc_auc_score as auc  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

y = data.load(with_original=False).train["attrition"].to_numpy()
if y.dtype.kind not in "iuf":
    y = (y == sorted(set(y))[-1]).astype(int)
va = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)]
out = {}
for t in ("rg", "rl"):
    zs = [np.load(f, allow_pickle=False) for f in sorted(glob.glob(f"data/external/banks/sweep1231/anshu361{t}/*.npz"))]
    for k in [k[5:] for k in zs[0].files if k.startswith("val__")]:
        o = np.zeros(len(y))
        for z, v in zip(zs, va, strict=True):
            o[v] = z["val__" + k]
        te = np.mean([z["test__" + k] for z in zs], 0)
        out[f"{t}|{k}|o"], out[f"{t}|{k}|t"] = o.astype(np.float32), te.astype(np.float32)
        print(t, f"{k:<36} {auc(y, o):.6f}", " sd ratio oof/test %.3f" % (o.std() / te.std()), flush=True)
np.savez("artifacts/logs/an361.npz", **out)
