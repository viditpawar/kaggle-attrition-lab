from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from attrition import cv, data, features, features_ext

STEPS = [("hpvte", "hp_"), ("pair_exact", "px_"), ("res3", "r3_")]


@pytest.fixture
def fold_data(sandbox):
    ds = data.load(with_original=False)
    ctx = {"numeric": ds.numeric, "categorical": ds.categorical, "features": ds.features, "seed": 42}
    fold = cv.load_folds("skf_k5_s42", ds.train["id"])
    return ds.train[ds.features], ds.train["attrition"], fold, ctx


@pytest.mark.parametrize("step,prefix", STEPS)
def test_shuffled_target_gives_chance_auc(fold_data, step, prefix):
    x, y, fold, ctx = fold_data
    y = pd.Series(np.random.default_rng(7).permutation(y))
    predictions = np.empty(len(y))
    for f in np.unique(fold):
        tr, va = fold != f, fold == f
        xt, (xv,) = features.apply_fold(x[tr], y[tr], [x[va]], [step], ctx)
        xt, xv = (d.filter(regex=f"^{prefix}") for d in (xt, xv))
        assert xt.shape[1] > 0 and (xt.nunique() > 1).any()
        model = LGBMClassifier(n_estimators=60, num_leaves=15, learning_rate=0.1, n_jobs=1, verbosity=-1)
        predictions[va] = model.fit(xt, y[tr]).predict_proba(xv)[:, 1]
    assert roc_auc_score(y, predictions) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("step,prefix", STEPS)
def test_validation_label_flip_and_seed_determinism(fold_data, step, prefix):
    x, y, fold, ctx = fold_data
    tr, va = fold != 0, fold == 0
    flipped = y.where(tr, 1 - y)

    def fit(labels):
        return features.apply_fold(x[tr], labels[tr], [x[va]], [step], ctx)

    xt, (xv,) = fit(y)
    xt_repeat, (xv_flipped,) = fit(flipped)
    assert len(xv.filter(regex=f"^{prefix}").columns) > 0
    pd.testing.assert_frame_equal(xv, xv_flipped)
    pd.testing.assert_frame_equal(xt, xt_repeat)


@pytest.mark.parametrize("step,prefix", STEPS)
def test_unseen_values_give_finite_encodings(fold_data, step, prefix):
    x, y, fold, ctx = fold_data
    tr = fold != 0
    unseen = x.loc[~tr].iloc[:2].copy()
    for c in ctx["categorical"]:
        unseen[c] = ["unseen category", None]
    for c in ctx["numeric"]:
        unseen[c] = [1e6, np.nan]
    _, (xv,) = features.apply_fold(x[tr], y[tr], [unseen], [step], ctx)
    values = xv.filter(regex=f"^{prefix}").to_numpy()
    assert values.shape[1] > 0
    assert np.isfinite(values).all()
    if step == "pair_exact":
        assert (values == 0).all()


@pytest.mark.parametrize("step,prefix", STEPS)
def test_inner_holdout_labels_do_not_affect_encodings(fold_data, monkeypatch, step, prefix):
    x, y, _, ctx = fold_data
    # Freeze membership to isolate encoder leakage from stratified split assignment.
    splits = list(features_ext._splits(y, ctx))
    holdout = splits[0][1]
    other_splits = features_ext._splits
    monkeypatch.setattr(
        features_ext, "_splits", lambda labels, ctx: iter(splits) if len(labels) == len(y)
        else other_splits(labels, ctx)
    )
    flipped = y.copy()
    flipped.iloc[holdout] = 1 - y.iloc[holdout]
    ctx = {**ctx, "params": {"pair_k": 2, "res3_m": 2}}
    xt, _ = features.apply_fold(x, y, [], [step], ctx)
    xt_flipped, _ = features.apply_fold(x, flipped, [], [step], ctx)
    a, b = (d.iloc[holdout].filter(regex=f"^{prefix}") for d in (xt, xt_flipped))
    names = a.columns.union(b.columns)
    assert len(names) > 0
    pd.testing.assert_frame_equal(
        a.reindex(columns=names, fill_value=0.0), b.reindex(columns=names, fill_value=0.0), check_dtype=False
    )
