"""T035 bigger stack probe: B0003's 71 members + every fold-verified, non-duplicate super-bank member (logits, as probabilities),
stacked with ensemble._nested_cv (weights fitted on folds != k, scored on k). Baseline = B0007's exact member set, same procedure."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import ensemble

R = Path("data/external/banks/sweep1214/dariushafshar")
reg = {json.loads(l)["run_id"]: json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8")}
b7 = reg["B0007"]["runs"]
oof, _ = ensemble.load(b7)
y, folds = oof["attrition"].to_numpy(), oof["fold"].to_numpy()
base_cols = [ensemble._logit(oof[r].to_numpy()) for r in reg["B0003"]["runs"]]
sel = set(Path("configs/bank_select/superbank.txt").read_text().split())
man = pd.read_csv(R / "members.csv")
man = man[man["in_stack"] & man["folds_check"].eq("exact") & man["dup_of"].isna()]
extra, names = [], []
for n in man["name"]:
    p = R / "oof" / f"{n}.npy"
    if not p.exists() or not (R / "test" / f"{n}.npy").exists():
        continue
    z = np.load(p, allow_pickle=False).astype(np.float64)
    if any(abs(np.corrcoef(z, c)[0, 1]) > 0.9999 for c in base_cols):
        continue
    extra.append(z)
    names.append(n)
# B0007's 6 'assumed'-fold members are added too so the big stack is a superset of B0007
for n in sorted(sel - set(names)):
    extra.append(np.load(R / "oof" / f"{n}.npy", allow_pickle=False).astype(np.float64))
    names.append(n)
print(len(names), "super-bank members; total columns", len(base_cols) + len(names), flush=True)
P = lambda Z: 1 / (1 + np.exp(-np.column_stack(Z)))  # noqa: E731  ensemble blenders take probabilities
X7 = oof[b7].to_numpy()
_, fa, auc7 = ensemble._nested_cv(X7, y, folds, "logit", 1.0)
print(f"B0007 set ({len(b7)}) logit C=1: {auc7:.7f} folds {np.round(fa, 6).tolist()}", flush=True)
X = P(base_cols + extra)
for method, C in (("logit", 1.0), ("logit", 0.1), ("logit", 0.01), ("nnlogit", 1.0)):
    _, fa, a = ensemble._nested_cv(X, y, folds, method, C)
    print(f"big ({X.shape[1]}) {method} C={C}: {a:.7f} (d vs B0007 {a - auc7:+.7f}) folds {np.round(fa, 6).tolist()}", flush=True)
Path("artifacts/logs/big_stack_members.txt").write_text("\n".join(names) + "\n")
