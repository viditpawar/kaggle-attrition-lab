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
PINS = paths.CONFIGS / "bank_pins.json"  # dataset id, last-updated version, provenance, sha256 per file (committed)
BANKS = {
    "dimitrios": {
        "ref": "dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "license": "CC0-1.0",
        "dir": "external/banks/dimitrios", "oof": "oof_predictions.parquet", "test": "test_predictions.parquet",
        "members": "members.csv", "tag": "dim", "scale": "prob",
    },
    "dimitrios_v2": {  # new upstream version 2026-12-08 (adds m022, m027, m028); same folds as v1
        "ref": "dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "license": "CC0-1.0",
        "dir": "external/banks/new/dimitrios_v2", "oof": "oof_predictions.parquet", "test": "test_predictions.parquet",
        "members": "members.csv", "tag": "dm2", "scale": "prob",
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
    "superbank": {  # aggregated public OOFs on the shared 5-fold split, stored as logits; per-member licence/provenance in
        # members.csv (only open licences included by its author); we import only the T032-screened subset
        "ref": "dariushafshar/s6e12-oof-super-bank", "license": "CC-BY-4.0",
        "dir": "external/banks/sweep1214/dariushafshar", "format": "npy", "layout": "dirs",
        "members": "members.csv", "member_cols": ["name", "oof_auc"], "tag": "sb", "scale": "logit",
        "fold_file": "folds_skf5_seed42.npy", "select": "configs/bank_select/superbank.txt",
    },
    "superbank_big": {  # same pinned source as superbank; T035 selection = every fold-'exact', non-duplicate in-stack member
        # (+ B0007's 21); stacked with strong L2 (C=0.01)
        "ref": "dariushafshar/s6e12-oof-super-bank", "license": "CC-BY-4.0",
        "dir": "external/banks/sweep1214/dariushafshar", "format": "npy", "layout": "dirs",
        "members": "members.csv", "member_cols": ["name", "oof_auc"], "tag": "sb", "scale": "logit",
        "fold_file": "folds_skf5_seed42.npy", "select": "configs/bank_select/superbank_big.txt",
    },
    "superbank1226": {  # Dec-17 version of the super-bank; T038-screened subset (non-stack members only)
        "ref": "dariushafshar/s6e12-oof-super-bank", "license": "CC-BY-4.0",
        "dir": "external/banks/sweep1226/dariushafshar", "format": "npy", "layout": "dirs",
        "members": "members.csv", "member_cols": ["name", "oof_auc"], "tag": "sb", "scale": "logit",
        "fold_file": "folds_skf5_seed42.npy", "select": "configs/bank_select/superbank1226.txt",
    },
    "superbank1226x": {  # Dec-17 super-bank: ALL eligible members with verified fold files (folds_check "exact"), no
        # per-member selection (T040 kitchen-sink probe); 25 amanatar base models (meta_stack family excluded) + 1 dimitrios
        "ref": "dariushafshar/s6e12-oof-super-bank", "license": "CC-BY-4.0",
        "dir": "external/banks/sweep1226/dariushafshar", "format": "npy", "layout": "dirs",
        "members": "members.csv", "member_cols": ["name", "oof_auc"], "tag": "sb", "scale": "logit",
        "fold_file": "folds_skf5_seed42.npy", "select": "configs/bank_select/superbank1226x.txt",
    },
    "amanatar1226": {  # amanatar 5-fold canonical bank (Apache-2.0): base members not reachable via the super-bank, all
        # remaining non-meta_stack members after |r|<0.9995 dedup (T040, no per-member selection); all logit-scale
        "ref": "amanatar/s6e12-5fold-canonical-oof-bank", "license": "Apache-2.0",
        "dir": "external/banks/sweep1226/amanatar", "format": "npy", "layout": "prefix",
        "members": "members.csv", "member_cols": ["model", "oof_auc"], "tag": "am", "scale": "logit",
        "fold_file": "folds_5f_seed42.npy", "select": "configs/bank_select/amanatar1226.txt",
    },
    "giraffe1226": {  # superduperspacezebra GIRAFFE bank (CC0): k-series members not in its manifest -> selection list only;
        # folds: shipped id_fold_map.csv fold5 verified bijective with skf_k5_s42 (fold10 = nested skf_k10_s42, T037/T038)
        "ref": "superduperspacezebra/s6e12-giraffe-pure-oof-bank", "license": "CC0-1.0",
        "dir": "external/banks/sweep1226/superduperspacezebra", "format": "npy", "members": None,
        "member_cols": ["stem", "oof_roc_auc"], "tag": "gf", "scale": "logit",
        "fold_csv": ["id_fold_map.csv", "fold5"], "select": "configs/bank_select/giraffe1226.txt",
    },
    "gpt2_vedant": {  # vedant26s GPT-2 fixed column order, label-first LLR (CC BY 4.0); rows in competition order, fold column
        "ref": "vedant26s/s6e12-gpt2-fixed-order-oof", "license": "CC-BY-4.0",
        "dir": "external/banks/sweep1226/vedant26s", "oof": "gpt2_oof.parquet", "test": "gpt2_test.parquet",
        "rows_in_order": True, "tag": "vd", "scale": "logit",
    },
    "anshu383": {  # anshumansingh001 #383 GAM-offset nets (CC0), 3-seed; rows in competition order, scores standardized -> scale_mult
        # puts them on the stack's logit scale. Folds declared (SKF5-42), lineage ratio 77-82 (T041)
        "ref": "anshumansingh001/s6e12-endgame-r383-r385", "license": "CC0-1.0",
        "dir": "external/banks/sweep1231/anshu383/r383", "format": "npy", "members": None,
        "member_cols": ["stem", "oof_auc"], "tag": "an", "scale": "logit", "scale_mult": 1.64,
        "folds_declared": "StratifiedKFold(5, shuffle=True, random_state=42) (report_383.json canonical_folds SKF5-42)",
        "select": "configs/bank_select/anshu383.txt",
    },
    "zebra10": {  # 10-fold members (StratifiedKFold(10, 42) declared): each OOF value is still out-of-fold for its
        # own row, but folds differ from ours -> flagged class, reported with and without (review #5-2)
        "ref": "superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof", "license": "CC0-1.0",
        "dir": "external/banks/zebra", "format": "npy", "manifest_filter": {"folds": 10},
        "members": "manifest.csv", "member_cols": ["member", "oof_auc"], "tag": "zt", "scale": "logit",
        "folds_declared": "StratifiedKFold(10, shuffle=True, random_state=42) - NESTED in skf_k5_s42 (each 10-fold = half of one 5-fold; T037)",
    },
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pins(name: str, spec: dict, given: bool) -> dict | None:
    """Pinned sha256 per file. Registered banks MUST be pinned; ad-hoc specs (tests) may pin via spec['sha256']."""
    if "sha256" in spec:
        return spec["sha256"]
    if given:
        return None
    pins = json.loads(PINS.read_text(encoding="utf-8")) if PINS.exists() else {}
    if name not in pins:
        raise ValueError(f"{name}: no pinned checksums in {PINS.name}; audit and pin before importing")
    return pins[name]["files"]


def _file(root: Path, f: str, pins: dict | None, name: str) -> Path:
    """Path of a source file, verified against its pin (refuses unpinned or changed files)."""
    p = root / f
    if pins is not None:
        if f not in pins:
            raise ValueError(f"{name}: {f} is not pinned; audit and pin before importing")
        if _sha256(p) != pins[f]:
            raise ValueError(f"{name}: checksum mismatch for {f}; re-audit the new upstream version first")
    return p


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
    given = spec is not None
    spec = spec or BANKS[name]
    root = paths.data_root() / spec["dir"]
    pins = _pins(name, spec, given)
    used: list[str] = []

    def src(f: str) -> Path:
        used.append(f)
        return _file(root, f, pins, name)

    if pins is not None and "sha256" in spec:  # explicit pins: verify all up front
        for f in spec["sha256"]:
            src(f)
    ds = data.load(with_original=False)
    ours = pd.DataFrame({ID: ds.train[ID].to_numpy(), TARGET: ds.train[TARGET].to_numpy(),
                         "fold": np.asarray(load_folds("skf_k5_s42", ds.train[ID]))})
    mcol, acol = spec.get("member_cols", ["model_id", "cv_auc"])
    if spec.get("format") == "npy":  # bare arrays in competition row order (train.csv / test.csv order)
        man = pd.read_csv(src(spec["members"])) if spec.get("members") else pd.DataFrame({mcol: []})
        if not spec.get("members"):  # no manifest: members come only from the pinned selection list (no reported AUCs)
            man = pd.DataFrame({mcol: (paths.ROOT / spec["select"]).read_text(encoding="utf-8").split()})
        for k, v in spec.get("manifest_filter", {}).items():
            man = man[man[k] == v]
        if spec.get("select"):  # explicit member subset (screened); every name must exist in the manifest
            sel = (paths.ROOT / spec["select"]).read_text(encoding="utf-8").split()
            if missing := sorted(set(sel) - set(man[mcol])):
                raise ValueError(f"{name}: selected members not in manifest: {missing}")
            man = man[man[mcol].isin(sel)]
        npy = {"dirs": lambda m, part: f"{part}/{m}.npy", "prefix": lambda m, part: f"{part}_{m}.npy"}.get(
            spec.get("layout"), lambda m, part: f"{m}_{part}.npy")
        oof = pd.DataFrame({ID: ds.train[ID].to_numpy()})
        test = pd.DataFrame({ID: ds.test[ID].to_numpy()})
        for mem in man[mcol]:
            a, b = (np.load(src(npy(mem, part)), allow_pickle=False).astype(np.float64).ravel()
                    for part in ("oof", "test"))
            if len(a) != len(oof) or len(b) != len(test):
                raise ValueError(f"{name}: {mem} has {len(a)}/{len(b)} rows, expected {len(oof)}/{len(test)}")
            oof[mem], test[mem] = a * spec.get("scale_mult", 1.0), b * spec.get("scale_mult", 1.0)
        if spec.get("fold_file"):  # shipped fold assignment in competition row order -> verified bijectively below
            oof["fold"] = np.load(src(spec["fold_file"]), allow_pickle=False).astype(int).ravel()
        if spec.get("fold_csv"):  # shipped id -> fold map (csv): [file, column]
            fm = pd.read_csv(src(spec["fold_csv"][0])).set_index(ID)[spec["fold_csv"][1]]
            oof["fold"] = fm.loc[oof[ID]].to_numpy().astype(int)
    else:
        oof = pd.read_parquet(src(spec["oof"]))
        test = pd.read_parquet(src(spec["test"]))
        if spec.get("rows_in_order"):  # no id column: rows are in train.csv / test.csv order (length checked by _check_ids)
            if len(oof) != len(ds.train) or len(test) != len(ds.test):
                raise ValueError(f"{name}: row counts differ from train/test")
            oof.insert(0, ID, ds.train[ID].to_numpy())
            test.insert(0, ID, ds.test[ID].to_numpy())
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
    reported = pd.read_csv(src(spec["members"])).set_index(mcol)[acol] if spec.get("members") else {}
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
        json.dumps({**{k: v for k, v in spec.items() if k != "sha256"}, "sha256_verified": sorted(set(used)) if pins is not None else [],
                    "fold_check": fold_check,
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
