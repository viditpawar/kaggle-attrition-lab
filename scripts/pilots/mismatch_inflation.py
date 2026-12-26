"""T037: measure fold-mismatch inflation of nested stack CV. Same models trained on skf_k5_s7 (same training size) instead of
skf_k5_s42 are swapped into B0004's member set; meta-CV stays on skf_k5_s42. Any AUC change is fold-mismatch inflation."""
import json

import numpy as np
import pandas as pd

from attrition import ensemble, paths

reg = {json.loads(l)["run_id"]: json.loads(l) for l in open("experiments/registry.jsonl", encoding="utf-8")}
runs = reg["B0004"]["runs"]
oof, _ = ensemble.load(runs)
y, folds = oof["attrition"].to_numpy(), oof["fold"].to_numpy()


def col(run):
    o = pd.read_parquet(paths.artifact_dir("oof") / f"{run}.parquet").set_index("id").loc[oof["id"]]
    return o["pred"].to_numpy()


base = oof[runs].to_numpy()
_, fa0, a0 = ensemble._nested_cv(base, y, folds, "logit", 1.0)
print(f"B0004 set ({len(runs)}): {a0:.7f}")
for swap in (["E0008"], ["E0015"], ["E0008", "E0015"]):
    X = base.copy()
    for r in swap:
        X[:, runs.index(r)] = col(r + ".f7")
    _, fa, a = ensemble._nested_cv(X, y, folds, "logit", 1.0)
    print(f"swap {swap} -> s7 twins: {a:.7f}  inflation {a - a0:+.7f}  folds {np.round(np.array(fa) - fa0, 7).tolist()}")
for r in ("E0009", "E0006"):  # add-one: s42 version vs s7 twin
    for v in (r, r + ".f7"):
        _, fa, a = ensemble._nested_cv(np.c_[base, col(v)], y, folds, "logit", 1.0)
        print(f"add {v}: {a:.7f} ({a - a0:+.7f})")
