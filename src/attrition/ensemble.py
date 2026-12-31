"""Blend recorded runs. Weights are fitted with CV over the OOF folds (nested) so the reported blend CV is honest.

    uv run python -m attrition.ensemble --id B0001 --method logit --runs E0005 E0006 E0007 E0008
    methods: rankavg (equal weights, nothing fitted) | logit (L2 logistic regression on OOF logits) |
             hill (greedy forward selection with replacement on rank-normalised OOFs)
The blend is recorded like a run (results.csv / registry.jsonl, model="blend:<method>") so it can be submitted and compared.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from attrition import ID, TARGET, evaluate, paths, tracking


def _rank01(x: np.ndarray) -> np.ndarray:
    return (rankdata(x) - 0.5) / len(x)


def _logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def load(runs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = test = None
    for r in runs:
        o = evaluate.load_oof(r).rename(columns={"pred": r})
        t = pd.read_parquet(paths.artifact_dir("test") / f"{r}.parquet").rename(columns={"pred": r})
        if oof is not None:  # every run must share ids, targets and the fold scheme (Codex T009b #3)
            chk = oof[[ID, TARGET, "fold"]].merge(o[[ID, TARGET, "fold"]], on=ID, suffixes=("", "_r"))
            if len(chk) != len(oof) or (chk[TARGET] != chk[f"{TARGET}_r"]).any() or (chk["fold"] != chk["fold_r"]).any():
                raise ValueError(f"{r}: ids/targets/folds differ from {runs[0]}")
        oof = o if oof is None else oof.merge(o[[ID, r]], on=ID, validate="one_to_one")
        test = t if test is None else test.merge(t, on=ID, validate="one_to_one")
    return oof.sort_values(ID).reset_index(drop=True), test.sort_values(ID).reset_index(drop=True)


class Blender:
    def __init__(self, method: str, C: float = 1.0, hill_iters: int = 50):
        self.method, self.C, self.hill_iters = method, C, hill_iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> Blender:
        k = X.shape[1]
        if self.method == "rankavg":
            self.w = np.ones(k) / k
        elif self.method == "logit":
            self.lr = LogisticRegression(C=self.C, max_iter=2000).fit(_logit(X), y)
            self.w = self.lr.coef_[0]
        elif self.method == "logitnc":  # same model, exact Newton solver: lbfgs stops early on ~300 collinear members (T041)
            self.lr = LogisticRegression(C=self.C, max_iter=100, solver="newton-cholesky", tol=1e-8).fit(_logit(X), y)
            self.w = self.lr.coef_[0]
        elif self.method == "nnlogit":  # logistic stack with non-negative member weights (L2 = 1/C)
            from scipy.optimize import minimize

            Z = _logit(X)
            Zc = Z - Z.mean(axis=0)
            lam = 1.0 / (self.C * len(y))

            def f(theta):
                w, b = theta[:-1], theta[-1]
                m = Zc @ w + b
                p = 1 / (1 + np.exp(-m))
                loss = np.mean(np.logaddexp(0, m) - y * m) + 0.5 * lam * w @ w
                g = Zc.T @ (p - y) / len(y) + lam * w
                return loss, np.r_[g, np.mean(p - y)]

            x0 = np.r_[np.ones(k) / k, 0.0]
            r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * k + [(None, None)])
            self.w, self._b, self._mu = r.x[:-1], r.x[-1], Z.mean(axis=0)
        elif self.method == "logitavg":  # parameter-free: mean of member logits
            self.w = np.ones(k) / k
        elif self.method == "hill":
            R = np.column_stack([_rank01(X[:, j]) for j in range(k)])
            counts = np.zeros(k)
            best = max(range(k), key=lambda j: evaluate.auc(y, R[:, j]))
            counts[best] += 1
            cur = R[:, best].copy()
            best_auc = evaluate.auc(y, cur)
            for _ in range(self.hill_iters):
                n = counts.sum()
                cand = [(evaluate.auc(y, (cur * n + R[:, j]) / (n + 1)), j) for j in range(k)]
                a, j = max(cand)
                if a <= best_auc + 1e-7:
                    break
                counts[j] += 1
                cur = (cur * n + R[:, j]) / (n + 1)
                best_auc = a
            self.w = counts / counts.sum()
        else:
            raise ValueError(self.method)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.method in ("logit", "logitnc"):
            return self.lr.predict_proba(_logit(X))[:, 1]
        if self.method == "nnlogit":
            return 1 / (1 + np.exp(-((_logit(X) - self._mu) @ self.w + self._b)))
        if self.method == "logitavg":
            return 1 / (1 + np.exp(-(_logit(X) @ self.w)))
        R = np.column_stack([_rank01(X[:, j]) for j in range(X.shape[1])])
        return R @ self.w


def _nested_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray, method: str, C: float):
    nested = np.zeros(len(y))
    for f in np.unique(folds):  # weights never see the fold they are scored on
        b = Blender(method, C).fit(X[folds != f], y[folds != f])
        nested[folds == f] = b.predict(X[folds == f])
    if method not in ("logit", "logitnc", "nnlogit", "logitavg"):  # rank blends: common [0,1] scale per fold
        for f in np.unique(folds):
            nested[folds == f] = _rank01(nested[folds == f])
    fa = [evaluate.auc(y[folds == f], nested[folds == f]) for f in np.unique(folds)]
    return nested, fa, evaluate.auc(y, nested)


def ablate(runs: list[str], method: str, C: float = 1.0) -> dict[str, float]:
    """Leave-one-out contribution of each member: blend CV with all members minus blend CV without it."""
    oof, _ = load(runs)
    y, folds = oof[TARGET].to_numpy(), oof["fold"].to_numpy()
    full = _nested_cv(oof[runs].to_numpy(), y, folds, method, C)[2]
    out = {}
    for r in runs:
        rest = [x for x in runs if x != r]
        out[r] = full - _nested_cv(oof[rest].to_numpy(), y, folds, method, C)[2]
    print(f"blend of {len(runs)} ({method}): {full:.5f}; leave-one-out contribution:")
    for r, d in sorted(out.items(), key=lambda kv: -kv[1]):
        print(f"  {r:<12} {d:+.6f}")
    return out


def run(blend_id: str, runs: list[str], method: str, C: float = 1.0, note: str = "", record: bool = True) -> dict:
    t0 = time.time()
    oof, test = load(runs)
    X, y, folds = oof[runs].to_numpy(), oof[TARGET].to_numpy(), oof["fold"].to_numpy()
    nested, fa, pooled = _nested_cv(X, y, folds, method, C)
    final = Blender(method, C).fit(X, y)
    test_pred = final.predict(test[runs].to_numpy())
    if method not in ("logit", "logitnc", "nnlogit", "logitavg"):
        test_pred = _rank01(test_pred)
    res = {"run_id": blend_id, "cv_auc": pooled, "fold_mean": float(np.mean(fa)), "fold_std": float(np.std(fa, ddof=1)),
           "fold_aucs": fa, "weights": dict(zip(runs, np.round(final.w, 4).tolist(), strict=True)),
           "runtime_sec": round(time.time() - t0, 1)}
    print(f"[{blend_id}] {method} nested CV AUC {pooled:.5f} (folds {res['fold_mean']:.5f} ± {res['fold_std']:.5f}) "
          f"weights={res['weights']}")
    if not record:
        return res
    if tracking.run_exists(blend_id):
        raise FileExistsError(blend_id)
    pd.DataFrame({ID: oof[ID], TARGET: y, "fold": folds, "pred": nested}).to_parquet(
        paths.artifact_dir("oof") / f"{blend_id}.parquet", index=False)
    pd.DataFrame({ID: test[ID], "pred": test_pred}).to_parquet(paths.artifact_dir("test") / f"{blend_id}.parquet", index=False)
    tracking.append_result({
        "run_id": blend_id, "date_utc": tracking.now_utc(), "agent": "claude", "parent": "", "model": f"blend:{method}",
        "features": "+".join(runs), "original": "", "folds": "skf_k5_s42", "seed": "", "cv_auc": f"{pooled:.6f}",
        "fold_mean": f"{res['fold_mean']:.6f}", "fold_std": f"{res['fold_std']:.6f}",
        "fold_aucs": ";".join(f"{a:.6f}" for a in fa), "status": "new", "note": note or f"weights {res['weights']}"})
    tracking.append_registry({**res, "date_utc": tracking.now_utc(), "method": method, "runs": runs, "C": C,
                              **tracking.git_state(), "versions": tracking.versions()})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="blend run id (required unless --ablate)")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--method", choices=["rankavg", "logitavg", "logit", "logitnc", "nnlogit", "hill"], default="logit")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--ablate", action="store_true", help="print each member's leave-one-out contribution; no record")
    a = ap.parse_args()
    if a.ablate:
        ablate(a.runs, a.method, a.C)
        return
    if not a.id:
        ap.error("--id is required")
    run(a.id, a.runs, a.method, a.C, a.note, record=not a.no_record)


if __name__ == "__main__":
    main()
