from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from attrition import ID, TARGET, cv, data, ensemble, evaluate, models, nested, paths, train


def _config(sandbox, monkeypatch, run_id, *, model=None, steps=()):
    config_dir = sandbox / "configs" / "experiments"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "CONFIGS", config_dir.parent)
    cfg = {
        "id": run_id,
        "model": model or {"kind": "logreg"},
        "features": {"steps": list(steps)},
    }
    (config_dir / f"{run_id}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg


def test_nested_shuffled_target_is_chance(sandbox, monkeypatch):
    load = data.load

    def shuffled(*args, **kwargs):
        ds = load(*args, **kwargs)
        ds.train[TARGET] = np.random.default_rng(7).permutation(ds.train[TARGET].to_numpy())
        return ds

    monkeypatch.setattr(data, "load", shuffled)
    logreg = _config(sandbox, monkeypatch, "E9001", steps=["count"])
    lgbm = {"kind": "lgbm", "params": {"n_estimators": 20, "early_stopping_rounds": 5, "n_jobs": 1}}
    trees = _config(sandbox, monkeypatch, "E9002", model=lgbm, steps=["te_num"])
    runs = [train.run(cfg)["run_id"] for cfg in (logreg, trees)]

    result = nested.run(runs, C=0.4)
    standard = ensemble.run("comparison", runs, "logit", C=0.4, record=False)
    assert result["inner_fits"] == 40
    assert result["nested"]["rank_pooled_auc"] == pytest.approx(0.5, abs=0.05)
    assert list(result["nested"]["fold_aucs"]) == list(range(5))
    assert result["standard"]["cv_auc"] == pytest.approx(standard["cv_auc"], abs=1e-12)
    assert list(result["standard"]["fold_aucs"].values()) == pytest.approx(standard["fold_aucs"], abs=1e-12)


class _AgeModel(models.Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
        return {}

    def predict(self, X, base=None):
        return (X["age"].to_numpy() + self.seed) / 4096


def test_nested_cli_excludes_outer_rows_from_every_inner_fit(sandbox, monkeypatch):
    load = data.load

    def identifiable(*args, **kwargs):
        ds = load(*args, **kwargs)
        ds.train["age"] = ds.train[ID]
        ds.test["age"] = ds.test[ID]
        return ds

    monkeypatch.setattr(data, "load", identifiable)
    cv.create(5, 7)
    cfg = _config(sandbox, monkeypatch, "E9001")
    cfg.update(seed=43, _base_seed=42, cv={"folds": "skf_k5_s7"}, _folds_override=True)
    run_id = train.run(cfg)["run_id"]
    assert run_id == "E9001.s43.f7"
    original = {p: p.read_bytes() for p in (paths.results_csv(), paths.registry_jsonl())}
    ds = identifiable(with_original=False)
    folds = cv.load_folds("skf_k5_s7", ds.train[ID])
    y = ds.train[TARGET].to_numpy()
    keep = np.random.default_rng(0).random(len(y)) < 0.1
    seen = []

    class Spy(_AgeModel):
        def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
            inner = self.seed - 43
            seen.append(inner)
            assert self.device == "gpu"
            assert inner in (1, 2, 3, 4)
            tr = keep & (folds != 0) & (folds != inner)
            va = keep & (folds == inner)
            np.testing.assert_array_equal(X_tr["age"], ds.train.loc[tr, ID])
            np.testing.assert_array_equal(y_tr, y[tr])
            np.testing.assert_array_equal(X_va["age"], ds.train.loc[va, ID])
            np.testing.assert_array_equal(y_va, y[va])
            return {}

        def predict(self, X, base=None):
            np.testing.assert_array_equal(X["age"], ds.train.loc[keep & (folds == self.seed - 43), ID])
            return super().predict(X, base)

    monkeypatch.setitem(models.REGISTRY, "logreg", Spy)
    out = sandbox / "artifacts" / "nested" / "smoke.json"
    monkeypatch.setattr(sys, "argv", [
        "attrition.nested", "--runs", run_id, "--outer", "0", "--subsample", "0.1",
        "--device", "gpu", "--out", str(out),
    ])
    nested.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert seen == [1, 2, 3, 4]
    assert result["inner_fits"] == 4
    assert result["scheme"] == "skf_k5_s7"
    assert set(result["nested"]["weights"]["0"]) == {run_id}
    standard = ensemble.run("comparison", [run_id], "logit", record=False)
    assert result["standard"]["cv_auc"] == pytest.approx(standard["fold_aucs"][0])
    assert {p: p.read_bytes() for p in original} == original


def test_train_preserves_fold_predictions_and_test_average(sandbox, monkeypatch):
    monkeypatch.setitem(models.REGISTRY, "logreg", _AgeModel)
    cfg = _config(sandbox, monkeypatch, "E9001")
    result = train.run(cfg)
    ds = data.load(with_original=False)
    fold = cv.load_folds("skf_k5_s42", ds.train[ID])
    expected_oof = pd.DataFrame({
        ID: ds.train[ID], TARGET: ds.train[TARGET], "fold": fold,
        "pred": (ds.train["age"].to_numpy() + 42 + fold) / 4096,
    })
    pd.testing.assert_frame_equal(evaluate.load_oof("E9001"), expected_oof, check_exact=True)
    test_pred = pd.read_parquet(paths.artifact_dir("test") / "E9001.parquet")
    expected_test = np.zeros(len(ds.test))
    for f in range(5):
        expected_test += (ds.test["age"].to_numpy() + 42 + f) / 4096 / 5
    np.testing.assert_array_equal(test_pred["pred"], expected_test)
    np.testing.assert_array_equal(test_pred[ID], ds.test[ID])
    assert result["cv_auc"] == evaluate.auc(ds.train[TARGET].to_numpy(), expected_oof["pred"].to_numpy())


def test_logitnc_matches_converged_lbfgs():
    from attrition.ensemble import Blender

    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 5))
    y = (rng.random(4000) < 1 / (1 + np.exp(-z.sum(1) / 2))).astype(int)
    X = 1 / (1 + np.exp(-(z + rng.normal(size=z.shape))))
    a, b = Blender("logitnc", 0.1).fit(X, y), Blender("logit", 0.1).fit(X, y)
    assert np.allclose(a.w, b.w, atol=1e-3)
    assert np.allclose(a.predict(X), b.predict(X), atol=1e-3)
