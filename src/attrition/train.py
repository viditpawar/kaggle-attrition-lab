"""Run one experiment from a YAML config: per-fold fit -> OOF + test preds -> results.csv + registry.jsonl.

    uv run python -m attrition.train --config configs/experiments/E0001.yaml
    uv run python -m attrition.train --config configs/experiments/E0001.yaml --seed 43   # run id E0001.s43
    uv run python -m attrition.train --config ... --subsample 0.2 --no-record   # quick smoke/benchmark

Config keys: id, parent, hypothesis, model{kind, params, device}, features{steps, original}, cv{folds}, seed,
glm{mode: none|init|feature, fit_on: train|original, C, splines, inner_k}  (H07/H08).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from attrition import ID, TARGET, cv, data, evaluate, features, glm, manifest, models, paths, tracking


def load_config(path: str | Path) -> dict:
    return load_config_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_config_dict(cfg: dict) -> dict:
    """Fill defaults in place (also used by tests)."""
    cfg.setdefault("parent", None)
    cfg.setdefault("seed", 42)
    cfg.setdefault("features", {})
    cfg["features"].setdefault("steps", [])
    cfg["features"].setdefault("original", "none")
    cfg.setdefault("cv", {}).setdefault("folds", "skf_k5_s42")
    cfg["model"].setdefault("params", {})
    cfg["model"].setdefault("device", "cpu")
    g = cfg.setdefault("glm", {})
    g.setdefault("mode", "none")
    g.setdefault("fit_on", "train")
    g.setdefault("C", 1.0)
    g.setdefault("splines", 0)
    g.setdefault("inner_k", 5)
    return cfg


def needs_original(cfg: dict) -> bool:
    return cfg["features"]["original"] != "none" or cfg["glm"]["fit_on"] == "original"


def cv_predict(
    cfg: dict, ds: data.Dataset, fold: np.ndarray, *, row_mask: np.ndarray | None = None,
    predict_test: bool = False, label: str,
) -> tuple[pd.DataFrame, np.ndarray | None, list[dict], int]:
    """Fit and predict over the supplied folds, optionally dropping rows before feature engineering."""
    g = cfg["glm"]
    features.validate_steps(cfg["features"]["steps"])
    train, test = ds.train, ds.test
    if row_mask is not None:
        train, fold = train.loc[row_mask].reset_index(drop=True), fold[row_mask]

    # Label-free global steps on train+test (original excluded: different distribution).
    ctx = {"features": ds.features, "categorical": ds.categorical, "numeric": ds.numeric,
           "params": cfg["features"].get("params", {}), "seed": cfg["seed"]}
    n_tr = len(train)
    both = features.apply_global(pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True),
                                 cfg["features"]["steps"], ctx)
    X_all = both.drop(columns=[ID])
    X, X_test = X_all.iloc[:n_tr].reset_index(drop=True), X_all.iloc[n_tr:].reset_index(drop=True)
    y = train[TARGET].to_numpy()
    use_orig = cfg["features"]["original"] == "rows" and ds.original is not None
    if use_orig:
        X_orig = features.apply_global(ds.original.drop(columns=[TARGET]).copy(), [], ctx)
        X_orig = X_orig.reindex(columns=X.columns)
        y_orig = ds.original[TARGET].to_numpy()
        X, X_test, X_orig = (d.assign(is_orig=np.int8(v)) for d, v in ((X, 0), (X_test, 0), (X_orig, 1)))

    oof = np.zeros(n_tr, dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64) if predict_test else None
    infos = []
    m_cfg = cfg["model"]
    fold_ids = np.unique(fold).tolist()
    for f in fold_ids:
        tr, va = fold != f, fold == f
        X_tr, y_tr = X.loc[tr], y[tr]
        if use_orig:  # original rows go to the TRAINING side only, never validation
            X_tr, y_tr = pd.concat([X_tr, X_orig], ignore_index=True), np.r_[y_tr, y_orig]
        X_tr, (X_va, X_te) = features.apply_fold(X_tr, pd.Series(y_tr), [X.loc[va], X_test],
                                                 cfg["features"]["steps"], ctx)
        b_tr = b_va = b_te = None
        if g["mode"] != "none":
            if g["fit_on"] == "original":
                o = ds.original
                b_tr, b_va, b_te = glm.external_margins(
                    o.drop(columns=[TARGET]), o[TARGET].to_numpy(),
                    [X_tr, X_va, X_te], ds.categorical, g["C"], g["splines"],
                )
            else:
                # raw features only: TE columns were cross-fitted on different inner splits (Codex T009b #2)
                raw = [c for c in X_tr.columns if c in ds.features]
                b_tr, (b_va, b_te) = glm.margins(
                    X_tr[raw], y_tr, [X_va[raw], X_te[raw]], ds.categorical, g["C"],
                    g["splines"], g["inner_k"], cfg["seed"] + f,
                    numeric_as_cat=g.get("numeric_as_cat", False), min_frequency=g.get("min_frequency", 20),
                )
            if g["mode"] == "feature":
                X_tr, X_va, X_te = (d.assign(glm_margin=b.astype(np.float32))
                                    for d, b in ((X_tr, b_tr), (X_va, b_va), (X_te, b_te)))
                b_tr = b_va = b_te = None
        model = models.make(m_cfg["kind"], m_cfg["params"], ds.categorical, m_cfg["device"], cfg["seed"] + f)
        info = model.fit(X_tr, y_tr, X_va, y[va], b_tr, b_va)
        oof[va] = model.predict(X_va, b_va)
        if test_pred is not None:
            test_pred += model.predict(X_te, b_te) / len(fold_ids)
        info["auc"] = evaluate.auc(y[va], oof[va])
        infos.append(info)
        details = json.dumps({x: v for x, v in info.items() if x != "auc"})
        print(f"  [{label}] fold {f}: auc={info['auc']:.5f} {details}")
    oof_df = pd.DataFrame({ID: train[ID].to_numpy(), TARGET: y, "fold": fold, "pred": oof})
    return oof_df, test_pred, infos, X.shape[1]


def run(
    cfg: dict, *, agent: str = "claude", note: str = "", record: bool = True, subsample: float | None = None,
    overwrite: bool = False, config_path: str = "", verify_manifest: bool = True,
) -> dict:
    t0 = time.time()
    cfg = load_config_dict(cfg)
    run_id = cfg["id"] if cfg["seed"] == cfg.get("_base_seed", cfg["seed"]) else f"{cfg['id']}.s{cfg['seed']}"
    if cfg.get("_folds_override"):  # re-confirmation on another locked scheme, e.g. E0009.f7
        run_id += "." + cfg["cv"]["folds"].replace("skf_k5_s", "f")
    if record and tracking.run_exists(run_id) and not overwrite:
        raise FileExistsError(f"run {run_id} already recorded; bump the id (results are append-only)")
    if verify_manifest and (problems := manifest.verify()):
        raise RuntimeError("data manifest check failed: " + "; ".join(problems))

    g, m_cfg = cfg["glm"], cfg["model"]
    ds = data.load(with_original=needs_original(cfg))
    fold = cv.load_folds(cfg["cv"]["folds"], ds.train[ID])
    keep = np.random.default_rng(0).random(len(fold)) < subsample if subsample else None
    oof, test_pred, infos, n_features = cv_predict(
        cfg, ds, fold, row_mask=keep, predict_test=True, label=run_id,
    )
    fa = [i["auc"] for i in infos]
    res = {"run_id": run_id, "cv_auc": evaluate.auc(oof[TARGET].to_numpy(), oof["pred"].to_numpy()),
           "fold_mean": float(np.mean(fa)),
           "fold_std": float(np.std(fa, ddof=1)), "fold_aucs": fa, "runtime_sec": round(time.time() - t0, 1)}
    print(f"[{run_id}] CV AUC {res['cv_auc']:.5f} (folds {res['fold_mean']:.5f} ± {res['fold_std']:.5f}) "
          f"in {res['runtime_sec']}s{'  [NOT RECORDED]' if not record else ''}")
    if not record:
        return res

    oof.to_parquet(paths.artifact_dir("oof") / f"{run_id}.parquet", index=False)
    pd.DataFrame({ID: ds.test[ID].to_numpy(), "pred": test_pred}).to_parquet(
        paths.artifact_dir("test") / f"{run_id}.parquet", index=False)
    tracking.append_result({
        "run_id": run_id, "date_utc": tracking.now_utc(), "agent": agent, "parent": cfg["parent"] or "",
        "model": m_cfg["kind"] + (f"[{m_cfg['device']}]" if m_cfg["device"] != "cpu" else ""),
        "features": ("+".join(cfg["features"]["steps"]) or "raw")
        + ("" if g["mode"] == "none" else f"+glm_{g['mode']}@{g['fit_on']}"),
        "original": cfg["features"]["original"],
        "folds": cfg["cv"]["folds"], "seed": cfg["seed"], "cv_auc": f"{res['cv_auc']:.6f}",
        "fold_mean": f"{res['fold_mean']:.6f}", "fold_std": f"{res['fold_std']:.6f}",
        "fold_aucs": ";".join(f"{a:.6f}" for a in fa), "public_lb": "", "status": "new",
        "note": note or cfg.get("hypothesis", "")[:120],
    })
    tracking.append_registry({
        **res, "date_utc": tracking.now_utc(), "agent": agent, "config_path": config_path, "config": cfg,
        "config_hash": tracking.config_hash(cfg), **tracking.git_state(),
        "folds_sha": cv.folds_sha(cfg["cv"]["folds"]),
        "manifest_sha": manifest.sha256(paths.manifest_path())[:16] if paths.manifest_path().exists() else "",
        "versions": tracking.versions(), "n_features": int(n_features), "fold_info": infos,
        "artifacts": {"oof": f"artifacts/oof/{run_id}.parquet", "test": f"artifacts/test/{run_id}.parquet"},
    })
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", choices=["cpu", "gpu"])
    ap.add_argument("--folds", help="override fold scheme (re-confirmation), e.g. skf_k5_s7")
    ap.add_argument("--agent", default="claude")
    ap.add_argument("--note", default="")
    ap.add_argument("--subsample", type=float)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["_base_seed"] = cfg["seed"]
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.device:
        cfg["model"]["device"] = a.device
    if a.folds:
        cfg["cv"]["folds"], cfg["_folds_override"] = a.folds, True
    if a.subsample and not a.no_record:
        ap.error("--subsample runs are not comparable; use --no-record")
    run(cfg, agent=a.agent, note=a.note, record=not a.no_record, subsample=a.subsample,
        overwrite=a.overwrite, config_path=a.config)


if __name__ == "__main__":
    main()
