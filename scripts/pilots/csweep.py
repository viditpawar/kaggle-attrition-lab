"""T041: C sweep with the converged solver (B18 members, +2 new nets), nested; ridge-to-prior variants; stack averaging."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403

N20 = np.arange(n18 + 2)
rec = pd.read_parquet("artifacts/oof/B0018.parquet").set_index("id").loc[Y["id"]].pred.to_numpy()
fr = folds_auc(rec)
print("recorded B0018", round(auc(y, rec), 7))
for lab, ix in (("B18", B18), ("B18+383", N20)):
    for C in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        p = nested(ix, C)
        t = test(ix, C)
        print(f"{lab:<8} C={C:<6} {auc(y, p):.7f} vs rec {np.round((folds_auc(p)-fr)*1e5,1)}e-5 sd oof/test {p.std():.4f}/{t.std():.4f}", flush=True)
# exactness: true Newton refit check of the quadratic approximation was B18 0.8380597 / +383 0.8381184 at C=0.003
