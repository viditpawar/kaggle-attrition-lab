"""Confirm blend CV with inner OOFs built separately for each outer fold."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from attrition import ID, TARGET, cv, data, ensemble, evaluate, manifest, paths, train


def _member_config(run_id: str, device: str | None) -> dict:
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)(?:\.s(\d+))?(?:\.([A-Za-z0-9_-]+))?", run_id)
    if match is None:
        raise ValueError(f"invalid member run id: {run_id}")
    base, seed, scheme = match.groups()
    cfg = train.load_config(paths.CONFIGS / "experiments" / f"{base}.yaml")
    if seed is not None:
        cfg["seed"] = int(seed)
    if scheme is not None:
        cfg["cv"]["folds"] = f"skf_k5_s{scheme[1:]}" if re.fullmatch(r"f\d+", scheme) else scheme
    if device is not None:
        cfg["model"]["device"] = device
    return cfg


def _outer_oof(runs: list[str], rows: pd.DataFrame, folds: np.ndarray) -> pd.DataFrame:
    aligned = rows[[ID, TARGET]].assign(fold=folds).set_index(ID)
    if not aligned.index.is_unique:
        raise ValueError("training ids must be unique")
    for run_id in runs:
        saved = evaluate.load_oof(run_id).set_index(ID)
        if not saved.index.is_unique:
            raise ValueError(f"{run_id}: OOF ids must be unique")
        if len(saved) != len(aligned):
            raise ValueError(f"{run_id}: OOF does not cover the full training set")
        saved = saved.reindex(aligned.index)
        if not np.array_equal(saved[[TARGET, "fold"]].to_numpy(), aligned[[TARGET, "fold"]].to_numpy()):
            raise ValueError(f"{run_id}: OOF ids, targets or folds differ from the locked training data")
        pred = saved["pred"].to_numpy()
        if not np.isfinite(pred).all():
            raise ValueError(f"{run_id}: OOF contains non-finite predictions")
        aligned[run_id] = pred
    return aligned.sort_index()


def _scores(y: np.ndarray, fold: np.ndarray, pred: np.ndarray, outer: list[int], method: str) -> dict:
    scored = np.isin(fold, outer)
    y, fold, pred = y[scored], fold[scored], pred[scored]
    ranked = np.empty_like(pred)
    fold_aucs = {}
    for f in outer:
        mask = fold == f
        ranked[mask] = ensemble._rank01(pred[mask])
        fold_aucs[f] = evaluate.auc(y[mask], pred[mask])
    rank_auc = evaluate.auc(y, ranked)
    return {
        "cv_auc": evaluate.auc(y, pred) if method == "logit" else rank_auc,
        "rank_pooled_auc": rank_auc,
        "fold_aucs": fold_aucs,
    }


def run(runs: list[str], method: str = "logit", *, C: float = 1.0, outer: list[int] | None = None,
        device: str | None = None, subsample: float | None = None) -> dict:
    """Compare strictly nested weights with the standard ensemble's OOF-only CV."""
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("provide at least one member run and no duplicates")
    if subsample is not None and not 0 < subsample <= 1:
        raise ValueError("--subsample must be in (0, 1]")
    configs = [_member_config(run_id, device) for run_id in runs]
    schemes = {cfg["cv"]["folds"] for cfg in configs}
    if len(schemes) != 1:
        raise ValueError("member runs must use the same locked fold scheme")
    scheme = schemes.pop()
    if problems := manifest.verify():
        raise RuntimeError("data manifest check failed: " + "; ".join(problems))

    original_flags = [train.needs_original(cfg) for cfg in configs]
    datasets = {flag: data.load(with_original=flag) for flag in set(original_flags)}
    rows = datasets[original_flags[0]].train
    folds = cv.load_folds(scheme, rows[ID])
    fold_ids = np.unique(folds).tolist()
    if len(fold_ids) < 3:
        raise ValueError("nested CV requires at least three folds")
    if outer is None:
        outer = fold_ids
    if not outer or len(outer) != len(set(outer)) or not set(outer) <= set(fold_ids):
        raise ValueError(f"--outer must contain distinct fold ids from {fold_ids}")
    outer = sorted(outer)

    oof = _outer_oof(runs, rows, folds)
    X, y, fold = oof[runs].to_numpy(), oof[TARGET].to_numpy(), oof["fold"].to_numpy()
    y_train = rows[TARGET].to_numpy()
    keep = np.ones(len(folds), dtype=bool)
    if subsample is not None:
        keep = np.random.default_rng(0).random(len(folds)) < subsample
    for f in fold_ids:
        if outer != [f] and len(np.unique(y_train[keep & (folds == f)])) < 2:
            raise ValueError(f"inner fold {f} needs both target classes; increase --subsample")

    nested_pred, standard_pred = np.empty(len(y)), np.empty(len(y))
    weights, standard_weights = {}, {}
    for f in outer:
        inner_mask = keep & (folds != f)
        columns = []
        for run_id, cfg, flag in zip(runs, configs, original_flags, strict=True):
            inner_oof, _, _, _ = train.cv_predict(
                cfg, datasets[flag], folds, row_mask=inner_mask, label=f"{run_id} outer {f}",
            )
            columns.append(inner_oof["pred"].to_numpy())

        held_out = fold == f
        blender = ensemble.Blender(method, C).fit(np.column_stack(columns), y_train[inner_mask])
        nested_pred[held_out] = blender.predict(X[held_out])
        weights[f] = dict(zip(runs, blender.w.tolist(), strict=True))

        # Same weight fit and outer prediction as ensemble.run, using just its OOF inputs.
        standard = ensemble.Blender(method, C).fit(X[~held_out], y[~held_out])
        standard_pred[held_out] = standard.predict(X[held_out])
        standard_weights[f] = dict(zip(runs, standard.w.tolist(), strict=True))

    return {
        "runs": runs, "method": method, "C": C, "scheme": scheme, "outer": outer,
        "device_override": device, "subsample": subsample,
        "inner_fits": len(runs) * len(outer) * (len(fold_ids) - 1),
        "nested": {**_scores(y, fold, nested_pred, outer, method), "weights": weights},
        "standard": {**_scores(y, fold, standard_pred, outer, method), "weights": standard_weights},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--method", choices=["rankavg", "logit", "hill"], default="logit")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--outer", nargs="+", type=int, help="score these outer folds (default: all)")
    ap.add_argument("--device", choices=["cpu", "gpu"], help="override member training devices")
    ap.add_argument("--subsample", type=float, help="fraction of rows retained for inner CV only")
    ap.add_argument("--out", type=Path, help="also write the report to this JSON path")
    a = ap.parse_args()
    if a.out and a.out.suffix.lower() != ".json":
        ap.error("--out must be a .json path")
    result = run(a.runs, a.method, C=a.C, outer=a.outer, device=a.device, subsample=a.subsample)
    report = json.dumps(result, indent=2, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
