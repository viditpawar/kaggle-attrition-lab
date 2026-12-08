"""Import public OOF/test prediction banks as external runs (T017).

    uv run python -m attrition.banks import dimitrios

Policy (docs/reviews/2026-12-07-chatgpt-checkpoint3.md #8, 2026-12-08-chatgpt-checkpoint4.md #4):
- only banks with a recorded license + provenance (BANKS below); files are read as parquet/npy without pickles;
- the bank's fold partition must equal our locked `skf_k5_s42` exactly, otherwise the import is refused;
- every member's AUC is recomputed and stored next to the reported one;
- members are written as artifacts `X<tag>_<member>` (OOF + test); they never enter results.csv as our own runs.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from attrition import ID, TARGET, data, evaluate, paths
from attrition.cv import load_folds

BANKS = {
    "dimitrios": {
        "ref": "dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "license": "CC0-1.0",
        "dir": "external/banks/dimitrios", "oof": "oof_predictions.parquet", "test": "test_predictions.parquet",
        "members": "members.csv", "tag": "dim",
    },
}


def import_bank(name: str) -> pd.DataFrame:
    spec = BANKS[name]
    root = paths.data_root() / spec["dir"]
    ds = data.load(with_original=False)
    ours = pd.DataFrame({ID: ds.train[ID].to_numpy(), TARGET: ds.train[TARGET].to_numpy(),
                         "fold": np.asarray(load_folds("skf_k5_s42", ds.train[ID]))})
    oof = pd.read_parquet(root / spec["oof"])
    test = pd.read_parquet(root / spec["test"])
    m = ours.merge(oof, on=ID, how="left", suffixes=("", "_bank"))
    if m["fold_bank"].isna().any() or (m[TARGET] != m[f"{TARGET}_bank"]).any():
        raise ValueError(f"{name}: ids/targets do not match the competition train set")
    same = pd.crosstab(m["fold"], m["fold_bank"]).gt(0).sum(axis=1).eq(1).all()
    if not same:
        raise ValueError(f"{name}: fold partition differs from skf_k5_s42; refusing import")
    if set(test[ID]) != set(ds.test[ID]):
        raise ValueError(f"{name}: test ids do not match")
    reported = pd.read_csv(root / spec["members"]).set_index("model_id")["cv_auc"] if spec.get("members") else {}
    cols = [c for c in oof.columns if c not in (ID, "fold", TARGET)]
    rows = []
    for c in cols:
        run = f"X{spec['tag']}_{c}"
        pd.DataFrame({ID: m[ID], TARGET: m[TARGET], "fold": m["fold"], "pred": m[c].to_numpy(np.float64)}).to_parquet(
            paths.artifact_dir("oof") / f"{run}.parquet", index=False)
        t = ds.test[[ID]].merge(test[[ID, c]], on=ID, how="left")
        pd.DataFrame({ID: t[ID], "pred": t[c].to_numpy(np.float64)}).to_parquet(
            paths.artifact_dir("test") / f"{run}.parquet", index=False)
        rows.append({"run": run, "auc": evaluate.auc(m[TARGET], m[c]), "reported": reported.get(c)})
    out = pd.DataFrame(rows).sort_values("auc", ascending=False)
    (paths.artifact_dir("banks") / f"{name}.json").write_text(
        json.dumps({**spec, "members": out.to_dict("records")}, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["import"])
    ap.add_argument("name", choices=sorted(BANKS))
    a = ap.parse_args()
    print(import_bank(a.name).to_string(index=False))


if __name__ == "__main__":
    main()
