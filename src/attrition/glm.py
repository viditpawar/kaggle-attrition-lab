"""Logistic-regression (GLM) margins, used as a GBDT init score (H08) or as a feature (H07).

Fold safety: margins for the training rows are cross-fitted (inner K-fold), so the GBDT never sees in-sample GLM
margins; margins for validation/test rows come from a GLM fit on the full training part of the fold.
`fit_on: original` fits the GLM on the external original dataset only (no competition labels involved).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


class _AsStr:
    """Picklable transformer: cast every column to str (per-value one-hot of numerics, H14)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.astype(str)


def pipeline(X: pd.DataFrame, categorical: list[str], C: float = 1.0, splines: int = 0, seed: int = 0,
             numeric_as_cat: bool = False, min_frequency: int = 20):
    if numeric_as_cat:
        return make_pipeline(_AsStr(), OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency),
                             LogisticRegression(C=C, max_iter=5000, random_state=seed))
    cats = [c for c in categorical if c in X.columns]
    nums = [c for c in X.columns if c not in cats]
    num_steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if splines:
        num_steps.append(SplineTransformer(n_knots=splines, degree=3))
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                             ("num", make_pipeline(*num_steps), nums)])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=5000, random_state=seed))


def margins(X_tr: pd.DataFrame, y_tr: np.ndarray, others: list[pd.DataFrame], categorical: list[str],
            C: float = 1.0, splines: int = 0, inner_k: int = 5, seed: int = 0,
            **opts) -> tuple[np.ndarray, list[np.ndarray]]:
    """Cross-fitted margins for X_tr; full-fit margins for each frame in `others`."""
    y_tr = np.asarray(y_tr)
    m_tr = np.zeros(len(X_tr))
    skf = StratifiedKFold(inner_k, shuffle=True, random_state=seed)
    for a, b in skf.split(np.zeros(len(y_tr)), y_tr):
        m = pipeline(X_tr, categorical, C, splines, seed, **opts).fit(X_tr.iloc[a], y_tr[a])
        m_tr[b] = m.decision_function(X_tr.iloc[b])
    full = pipeline(X_tr, categorical, C, splines, seed, **opts).fit(X_tr, y_tr)
    return m_tr, [full.decision_function(o) for o in others]


def external_margins(X_ext: pd.DataFrame, y_ext: np.ndarray, frames: list[pd.DataFrame], categorical: list[str],
                     C: float = 1.0, splines: int = 0, seed: int = 0) -> list[np.ndarray]:
    """GLM fit on external data only (no competition labels) -> margins for each frame."""
    cols = [c for c in X_ext.columns if c in frames[0].columns]
    full = pipeline(X_ext[cols], categorical, C, splines, seed).fit(X_ext[cols], y_ext)
    return [full.decision_function(f[cols]) for f in frames]
