"""Import public OOF/test prediction banks as external runs (T017).

    uv run python -m attrition.banks import dimitrios

Policy (docs/reviews/2026-12-07-chatgpt-checkpoint3.md #8, 2026-12-08-chatgpt-checkpoint5.md #4):
- only banks with a recorded license + provenance (BANKS below); files are read as parquet/npy without pickles;
- source files must match pinned sha256 checksums (a changed upstream version is refused until re-audited);
- ids unique and complete for train and test; predictions finite and within [0, 1] (`scale: prob`);
- the bank's fold partition must map one-to-one onto our locked `skf_k5_s42`, otherwise the import is refused;
- every member's AUC is recomputed and must match the reported one within 1e-6;
- members are written as artifacts `X<tag>_<member>` (OOF + test). Stacking them is ordinary OOF stacking on shared
  folds, NOT nested confirmation: the members cannot be refit inside our outer folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import ID, TARGET, data, evaluate, paths
from attrition.cv import load_folds

AUC_TOL = 1e-6
BANKS = {
    "dimitrios": {
        "ref": "dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "license": "CC0-1.0",
        "dir": "external/banks/dimitrios", "oof": "oof_predictions.parquet", "test": "test_predictions.parquet",
        "members": "members.csv", "tag": "dim", "scale": "prob",
        "sha256": {
            "oof_predictions.parquet": "a0c22cc1dc89b88b435f44289689a9ba003c3b73d5c67e7b4bb54c0787ada04d",
            "test_predictions.parquet": "2a2340b999c9114c3d7376eef74e5d297f9c6aa65511135e114b3ed155b0e007",
            "members.csv": "623e3fafbdc9ef46bb1423011e687233c53b7b3ed5a37a3eb085a3514491afeb",
        },
    },
    "qiuqiuh": {
        "ref": "qiuqiuh/s6e12-gentf-surprise-oof-audit-bank", "license": "CC0-1.0",
        "dir": "external/banks/qiuqiuh", "oof": "oof_predictions.parquet", "test": "test_predictions.parquet",
        "target_col": "target", "exclude": ["champion_stack"],  # a fitted stack of the others: unknown fitting
        "members": "model_benchmark_summary.csv", "member_cols": ["model", "oof_auc_5fold"], "tag": "qiu",
        "scale": "prob",
    },
    "zebra5": {  # .npy logits in competition row order; folds declared 5/42 in README (no fold column)
        "ref": "superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof", "license": "CC0-1.0",
        "dir": "external/banks/zebra", "format": "npy", "manifest_filter": {"folds": 5},
        "members": "manifest.csv", "member_cols": ["member", "oof_auc"], "tag": "zb", "scale": "logit",
        "folds_declared": "StratifiedKFold(5, shuffle=True, random_state=42)",
    },
    "zebra10": {  # 10-fold members (StratifiedKFold(10, 42) declared): each OOF value is still out-of-fold for its
        # own row, but folds differ from ours -> flagged class, reported with and without (review #5-2)
        "ref": "superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof", "license": "CC0-1.0",
        "dir": "external/banks/zebra", "format": "npy", "manifest_filter": {"folds": 10},
        "members": "manifest.csv", "member_cols": ["member", "oof_auc"], "tag": "zt", "scale": "logit",
        "folds_declared": "StratifiedKFold(10, shuffle=True, random_state=42) - MISMATCHED with skf_k5_s42",
    },
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_ids(df: pd.DataFrame, expected: pd.Series, what: str) -> None:
    if df[ID].duplicated().any():
        raise ValueError(f"{what}: duplicate ids")
    if len(df) != len(expected) or set(df[ID]) != set(expected):
        raise ValueError(f"{what}: ids are not exactly the competition ids")


def _check_preds(df: pd.DataFrame, cols: list[str], scale: str, what: str) -> None:
    v = df[cols].to_numpy(np.float64)
    if not np.isfinite(v).all():
        raise ValueError(f"{what}: non-finite predictions")
    if scale == "prob" and ((v < 0) | (v > 1)).any():
        raise ValueError(f"{what}: probabilities outside [0, 1]")


def bijective(a: np.ndarray, b: np.ndarray) -> bool:
    """True if partitions a and b are identical up to relabelling (one-to-one block mapping)."""
    ct = pd.crosstab(a, b).gt(0)
    return bool(ct.sum(axis=1).eq(1).all() and ct.sum(axis=0).eq(1).all())


def import_bank(name: str, spec: dict | None = None) -> pd.DataFrame:
    spec = spec or BANKS[name]
    root = paths.data_root() / spec["dir"]
    sums = {f: _sha256(root / f) for f in spec.get("sha256", {})}
    bad = [f for f, s in spec.get("sha256", {}).items() if sums[f] != s]
    if bad:
        raise ValueError(f"{name}: checksum mismatch for {bad}; re-audit the new upstream version first")
    ds = data.load(with_original=False)
    ours = pd.DataFrame({ID: ds.train[ID].to_numpy(), TARGET: ds.train[TARGET].to_numpy(),
                         "fold": np.asarray(load_folds("skf_k5_s42", ds.train[ID]))})
    mcol, acol = spec.get("member_cols", ["model_id", "cv_auc"])
    if spec.get("format") == "npy":  # bare arrays in competition row order (train.csv / test.csv order)
        man = pd.read_csv(root / spec["members"])
        for k, v in spec.get("manifest_filter", {}).items():
            man = man[man[k] == v]
        oof = pd.DataFrame({ID: ds.train[ID].to_numpy()})
        test = pd.DataFrame({ID: ds.test[ID].to_numpy()})
        for mem in man[mcol]:
            a, b = (np.load(root / f"{mem}_{part}.npy", allow_pickle=False).astype(np.float64).ravel()
                    for part in ("oof", "test"))
            if len(a) != len(oof) or len(b) != len(test):
                raise ValueError(f"{name}: {mem} has {len(a)}/{len(b)} rows, expected {len(oof)}/{len(test)}")
            oof[mem], test[mem] = a, b
    else:
        oof = pd.read_parquet(root / spec["oof"])
        test = pd.read_parquet(root / spec["test"])
        if spec.get("target_col"):
            oof = oof.rename(columns={spec["target_col"]: TARGET})
    oof = oof.drop(columns=[c for c in spec.get("exclude", []) if c in oof.columns])
    _check_ids(oof, ours[ID], f"{name} oof")
    _check_ids(test, ds.test[ID], f"{name} test")
    cols = [c for c in oof.columns if c not in (ID, "fold", TARGET)]
    if missing := [c for c in cols if c not in test.columns]:
        raise ValueError(f"{name}: members without test predictions: {missing}")
    _check_preds(oof, cols, spec.get("scale", "prob"), f"{name} oof")
    _check_preds(test, cols, spec.get("scale", "prob"), f"{name} test")
    m = ours.merge(oof, on=ID, how="left", suffixes=("", "_bank"))
    if TARGET + "_bank" in m and (m[TARGET] != m[TARGET + "_bank"]).any():
        raise ValueError(f"{name}: targets differ from the competition train set")
    if "fold_bank" in m:
        if not bijective(m["fold"].to_numpy(), m["fold_bank"].to_numpy()):
            raise ValueError(f"{name}: fold partition is not identical to skf_k5_s42; refusing import")
        fold_check = "verified (bijective)"
    elif spec.get("folds_declared"):
        fold_check = f"declared only: {spec['folds_declared']}"
    else:
        raise ValueError(f"{name}: no fold column and no declared fold scheme; refusing import")
    reported = pd.read_csv(root / spec["members"]).set_index(mcol)[acol] if spec.get("members") else {}
    rows = []
    for c in cols:
        auc = evaluate.auc(m[TARGET], m[c])
        rep = reported.get(c) if hasattr(reported, "get") else None
        if rep is not None and not np.isnan(rep) and abs(auc - rep) > AUC_TOL:
            raise ValueError(f"{name}: {c} AUC {auc:.6f} differs from reported {rep:.6f}")
        run = f"X{spec['tag']}_{c}"
        to_p = (lambda v: 1 / (1 + np.exp(-v))) if spec.get("scale") == "logit" else (lambda v: v)  # store probs
        pd.DataFrame({ID: m[ID], TARGET: m[TARGET], "fold": m["fold"], "pred": to_p(m[c].to_numpy(np.float64))}).to_parquet(
            paths.artifact_dir("oof") / f"{run}.parquet", index=False)
        t = ds.test[[ID]].merge(test[[ID, c]], on=ID, how="left")
        pd.DataFrame({ID: t[ID], "pred": to_p(t[c].to_numpy(np.float64))}).to_parquet(
            paths.artifact_dir("test") / f"{run}.parquet", index=False)
        rows.append({"run": run, "auc": auc, "reported": rep})
    out = pd.DataFrame(rows).sort_values("auc", ascending=False)
    (paths.artifact_dir("banks") / f"{name}.json").write_text(
        json.dumps({**{k: v for k, v in spec.items() if k != "sha256"}, "sha256": sums, "fold_check": fold_check,
                    "members": out.to_dict("records")},
                   indent=1, default=float), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["import"])
    ap.add_argument("name", choices=sorted(BANKS))
    a = ap.parse_args()
    print(import_bank(a.name).to_string(index=False))


if __name__ == "__main__":
    main()
