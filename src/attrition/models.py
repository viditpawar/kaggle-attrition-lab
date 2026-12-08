"""Uniform model wrappers: fit(X_tr, y_tr, X_va, y_va) -> info dict, predict(X) -> P(attrition=1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class Model:
    def __init__(self, params: dict[str, Any], categorical: list[str], device: str = "cpu", seed: int = 42):
        self.params, self.categorical, self.device, self.seed = dict(params), categorical, device, seed
        self.model = None

    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None) -> dict:  # pragma: no cover - interface
        """base_tr/base_va: optional per-row logit margins to boost from (GLM init score)."""
        raise NotImplementedError

    def predict(self, X, base=None) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class LGBM(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
        import lightgbm as lgb

        p = {"n_estimators": 5000, "learning_rate": 0.05, "verbose": -1, "n_jobs": -1, **self.params}
        es = p.pop("early_stopping_rounds", 200)
        self.model = lgb.LGBMClassifier(random_state=self.seed, **p)
        extra = {} if base_tr is None else {"init_score": base_tr, "eval_init_score": [base_va]}
        self.model.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), eval_metric="auc",
                       callbacks=[lgb.early_stopping(es, verbose=False)], **extra)
        return {"best_iteration": int(self.model.best_iteration_ or p["n_estimators"])}

    def predict(self, X, base=None):
        if base is None:
            return self.model.predict_proba(X)[:, 1]
        return sigmoid(self.model.predict(X, raw_score=True) + base)


class XGB(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
        import xgboost as xgb

        p = {"n_estimators": 5000, "learning_rate": 0.05, "tree_method": "hist", "eval_metric": "auc",
             "early_stopping_rounds": 200, "enable_categorical": True, "max_cat_to_onehot": 1, **self.params}
        self.model = xgb.XGBClassifier(random_state=self.seed, device="cuda" if self.device == "gpu" else "cpu", **p)
        extra = {} if base_tr is None else {"base_margin": base_tr, "base_margin_eval_set": [base_va]}
        self.model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False, **extra)
        bi = getattr(self.model, "best_iteration", None) if p.get("early_stopping_rounds") else None
        return {"best_iteration": int(bi) if bi is not None else int(p["n_estimators"])}

    def predict(self, X, base=None):
        return self.model.predict_proba(X, base_margin=base)[:, 1]


class CatB(Model):
    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.categorical:
            if c in X:
                X[c] = X[c].astype(str)
        return X

    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
        from catboost import CatBoostClassifier, Pool

        p = {"iterations": 5000, "learning_rate": 0.05, "eval_metric": "AUC", "od_type": "Iter",
             "od_wait": 200, "verbose": False, "thread_count": -1, **self.params}
        if self.device == "gpu":
            p.update(task_type="GPU", devices="0")
        cats = [c for c in self.categorical if c in X_tr]
        self.model = CatBoostClassifier(random_seed=self.seed, **p)
        tr = Pool(self._prep(X_tr), y_tr, cat_features=cats, baseline=base_tr)
        va = Pool(self._prep(X_va), y_va, cat_features=cats, baseline=base_va)
        self.model.fit(tr, eval_set=va, use_best_model=True)
        return {"best_iteration": int(self.model.get_best_iteration())}

    def predict(self, X, base=None):
        if base is None:
            return self.model.predict_proba(self._prep(X))[:, 1]
        return sigmoid(self.model.predict(self._prep(X), prediction_type="RawFormulaVal") + base)


class LogReg(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None):
        if base_tr is not None:
            raise ValueError("logreg does not take an init score; use glm.mode=feature instead")
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        params = dict(self.params)  # don't mutate across folds
        self.numeric_as_cat = params.pop("numeric_as_cat", False)  # H14: one-hot every exact value
        cats = list(X_tr.columns) if self.numeric_as_cat else [c for c in self.categorical if c in X_tr]
        nums = [c for c in X_tr.columns if c not in cats]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=params.pop("min_frequency", 1)), cats),
            ("num", StandardScaler(), nums),
        ])
        p = {"C": 1.0, "max_iter": 3000, **params}
        self.model = make_pipeline(pre, LogisticRegression(random_state=self.seed, **p))
        self.model.fit(self._prep(X_tr), y_tr)
        return {}

    def _prep(self, X):
        return X.astype(str) if self.numeric_as_cat else X

    def predict(self, X, base=None):
        return self.model.predict_proba(self._prep(X))[:, 1]


def _lazy_nn(class_name: str, module: str = "nn_models"):
    def create(params: dict, categorical: list[str], device: str, seed: int) -> Model:
        from importlib import import_module

        return getattr(import_module(f"attrition.{module}"), class_name)(params, categorical, device, seed)

    return create


REGISTRY = {
    "lgbm": LGBM, "xgb": XGB, "catboost": CatB, "logreg": LogReg,
    "realmlp": _lazy_nn("RealMLP"), "tabm": _lazy_nn("TabM"),
    "gentf": _lazy_nn("GenTF", "gentf"),
    "fieldtf": _lazy_nn("FieldTF", "fieldtf"),
}


def make(kind: str, params: dict, categorical: list[str], device: str, seed: int) -> Model:
    return REGISTRY[kind](params, categorical, device, seed)
