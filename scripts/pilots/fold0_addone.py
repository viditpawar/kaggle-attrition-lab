"""Fold-0 add-one probe: does a candidate prediction for fold-0 rows add to the B0003 member stack?
Stack weights are fitted on one half of fold 0 and scored on the other half (both directions, averaged)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate


def load_fold0():
    runs = ["B0003"]  # B0003's own nested OOF (weights fitted on folds != 0): a 2-input probe is far less noisy
    oof, _ = ensemble.load(runs)
    m = oof["fold"].to_numpy() == 0
    return oof.loc[m].reset_index(drop=True), runs


def addone(oof0, runs, cand: np.ndarray, seed: int = 0) -> dict:
    """cand aligned with oof0 rows (probabilities). Returns standalone AUC and add-one delta."""
    y = oof0["attrition"].to_numpy()
    Z = ensemble._logit(oof0[runs].to_numpy())
    c = ensemble._logit(np.clip(cand, 1e-6, 1 - 1e-6))[:, None]
    half = np.random.default_rng(seed).random(len(y)) < 0.5
    out = []
    for X in (Z, np.hstack([Z, c])):
        s = np.zeros(len(y))
        for a in (half, ~half):
            lr = LogisticRegression(C=1.0, max_iter=3000).fit(X[a], y[a])
            s[~a] = lr.decision_function(X[~a])
        out.append(np.mean([evaluate.auc(y[h], s[h]) for h in (half, ~half)]))
    return {"standalone": evaluate.auc(y, cand), "base": out[0], "with": out[1], "delta": out[1] - out[0]}
