from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from attrition import cv, data, evaluate, manifest, submission, tracking, train

LGBM_FAST = {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15, "early_stopping_rounds": 20}


def cfg(run_id="T0001", **kw):
    c = {"id": run_id, "parent": None, "hypothesis": "test", "seed": 42,
         "model": {"kind": "lgbm", "params": dict(LGBM_FAST), "device": "cpu"},
         "features": {"steps": [], "original": "none"}, "cv": {"folds": "skf_k5_s42"}}
    c.update(kw)
    return c


# ---------------- CV ----------------
def test_folds_deterministic_stratified_complete(sandbox):
    ds = data.load(with_original=False)
    f1, f2 = cv.make_folds(ds.train, 5, 42), cv.make_folds(ds.train, 5, 42)
    assert f1.equals(f2)
    assert set(f1["fold"]) == set(range(5)) and (f1["fold"] >= 0).all()
    assert f1["id"].is_unique and len(f1) == len(ds.train)
    rates = ds.train.assign(fold=f1["fold"].to_numpy()).groupby("fold")["attrition"].mean()
    assert rates.max() - rates.min() < 0.02


def test_fold_scheme_is_immutable(sandbox):
    with pytest.raises(FileExistsError):
        cv.create(5, 42)


def test_load_folds_rejects_unknown_ids(sandbox):
    with pytest.raises(ValueError):
        cv.load_folds("skf_k5_s42", pd.Series([10**9]))


# ---------------- data / manifest ----------------
def test_target_encoding_and_categoricals(sandbox):
    ds = data.load()
    assert set(ds.train["attrition"].unique()) <= {0, 1}
    assert {"department", "work_mode"} <= set(ds.categorical)
    assert ds.train["department"].dtype == ds.test["department"].dtype == ds.original["department"].dtype
    assert "employee_id" not in ds.original.columns


def test_manifest_detects_modified_file(sandbox):
    assert manifest.verify() == []
    p = sandbox / "data" / "raw" / "test.csv"
    p.write_text(p.read_text() + "\n")
    assert any("sha256 mismatch" in x for x in manifest.verify())


# ---------------- metrics ----------------
def test_delong_matches_sklearn_auc_and_detects_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    good = y + rng.normal(0, 0.8, 4000)
    bad = y + rng.normal(0, 2.0, 4000)
    d = evaluate.delong_paired(y, good, bad)
    assert d["auc1"] == pytest.approx(roc_auc_score(y, good), abs=1e-9)
    assert d["auc2"] == pytest.approx(roc_auc_score(y, bad), abs=1e-9)
    assert d["delta"] > 0 and d["p"] < 1e-6
    same = evaluate.delong_paired(y, good, good + 1e-12 * rng.normal(size=4000))
    assert same["p"] > 0.05


# ---------------- training / tracking / leakage ----------------
def test_train_end_to_end_records_reproducible_auc(sandbox):
    res = train.run(cfg(), verify_manifest=True)
    rows = tracking.read_results()
    assert [r["run_id"] for r in rows] == ["T0001"]
    oof = evaluate.load_oof("T0001")
    assert evaluate.auc(oof["attrition"].to_numpy(), oof["pred"].to_numpy()) == pytest.approx(res["cv_auc"])
    assert float(rows[0]["cv_auc"]) == pytest.approx(res["cv_auc"], abs=1e-6)
    assert res["cv_auc"] > 0.6  # signal exists in the synthetic generator
    with pytest.raises(FileExistsError):
        train.run(cfg())  # append-only: same run id refused


def test_shuffled_target_gives_chance_auc(sandbox, monkeypatch):
    """Leakage canary: with a permuted target, nothing in the pipeline should find signal."""
    original_load = data.load

    def shuffled(*a, **k):
        ds = original_load(*a, **k)
        ds.train["attrition"] = np.random.default_rng(7).permutation(ds.train["attrition"].to_numpy())
        return ds

    monkeypatch.setattr(data, "load", shuffled)
    cases = [([], "none", None), (["count"], "none", None), ([], "rows", None),
             (["te_num", "te_cat"], "none", None), (["te_num"], "rows", None), (["te_hier"], "none", None), (["te_pair_auto"], "none", None), (["orig_te", "te_num"], "none", None),
             ([], "none", {"mode": "init", "fit_on": "train", "inner_k": 3}),
             ([], "none", {"mode": "feature", "fit_on": "train", "inner_k": 3}),
             ([], "none", {"mode": "feature", "fit_on": "original"})]
    for steps, orig, g in cases:
        c = cfg("L", features={"steps": steps, "original": orig})
        if g:
            c["glm"] = g
        res = train.run(train.load_config_dict(c), record=False)
        assert abs(res["cv_auc"] - 0.5) < 0.05, (steps, orig, g, res["cv_auc"])


@pytest.mark.parametrize("kind", ["lgbm", "xgb", "catboost"])
def test_glm_init_score_runs_and_learns(sandbox, kind):
    params = {"lgbm": LGBM_FAST, "xgb": {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 2,
              "early_stopping_rounds": 20}, "catboost": {"iterations": 60, "depth": 2, "od_wait": 20}}[kind]
    c = cfg("G", model={"kind": kind, "params": dict(params), "device": "cpu"})
    c["glm"] = {"mode": "init", "fit_on": "train", "inner_k": 3}
    res = train.run(train.load_config_dict(c), record=False)
    assert res["cv_auc"] > 0.6


def test_original_rows_never_in_validation(sandbox):
    res = train.run(cfg("T0002", features={"steps": [], "original": "rows"}))
    oof = evaluate.load_oof("T0002")
    assert len(oof) == 3000 and oof["id"].is_unique  # OOF only covers competition train rows
    assert res["cv_auc"] > 0.5


def test_update_result_only_allows_safe_fields(sandbox):
    train.run(cfg("T0003"))
    tracking.update_result("T0003", status="baseline", public_lb="0.8")
    assert tracking.read_results()[0]["status"] == "baseline"
    with pytest.raises(ValueError):
        tracking.update_result("T0003", cv_auc="0.99")


# ---------------- submission ----------------
def test_submission_build_and_validate(sandbox):
    train.run(cfg("T0004"))
    out = submission.build("T0004", sandbox / "sub.csv")
    sample = pd.read_csv(sandbox / "data" / "raw" / "sample_submission.csv")
    sub = pd.read_csv(out)
    assert submission.validate(sub, sample) == []
    assert submission.validate(sub.iloc[:-1], sample)
    assert submission.validate(sub.assign(attrition=1.5), sample)
    assert submission.validate(sub.rename(columns={"attrition": "target"}), sample)


def test_ensemble_nested_cv_records_and_beats_chance(sandbox):
    from attrition import ensemble

    train.run(cfg("T0005"))
    train.run(cfg("T0006", seed=7))
    for method in ("rankavg", "logit", "hill"):
        res = ensemble.run(f"B_{method}", ["T0005", "T0006"], method)
        assert res["cv_auc"] > 0.6 and len(res["fold_aucs"]) == 5
    assert {r["run_id"] for r in tracking.read_results()} >= {"B_rankavg", "B_logit", "B_hill"}


def test_te_features_for_validation_rows_ignore_validation_labels(sandbox):
    """Codex T009b #1: flipping validation labels must not change any transformed feature."""
    from attrition import features

    ds = data.load(with_original=False)
    X = ds.train.drop(columns=["id", "attrition"])
    y = ds.train["attrition"].to_numpy()
    tr, va = np.arange(len(X)) % 5 != 0, np.arange(len(X)) % 5 == 0
    ctx = {"numeric": ds.numeric, "categorical": ds.categorical, "features": ds.features, "seed": 0,
           "params": {"pair_k": 3}}
    out = []
    for yy in (y, np.where(va, 1 - y, y)):
        _, (xv,) = features.apply_fold(X[tr], pd.Series(yy[tr]), [X[va]], ["te_num", "te_cat", "te_hier", "te_pair_auto"], ctx)
        out.append(xv.filter(regex="^te"))
    pd.testing.assert_frame_equal(out[0], out[1])
