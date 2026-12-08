from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from attrition import data
from attrition.ensemble import _logit

ROOT = Path('D:/GitHub/kaggle-attrition-lab')
PROCESSED = ROOT / 'data/processed'
ARTIFACTS = ROOT / 'artifacts'
TMP = Path('.tmp')


def load_fold():
    ds = data.load(with_original=False)
    locked = pd.read_parquet(PROCESSED / 'folds/skf_k5_s42.parquet').set_index('id')
    fold = locked.loc[ds.train.id, 'fold'].to_numpy()
    assert set(fold) == set(range(5))
    target = ds.train.attrition.to_numpy()
    ids = ds.train.id.to_numpy()[fold == 0]
    return (ds.train.loc[fold != 0, ds.features], target[fold != 0],
            ds.train.loc[fold == 0, ds.features], target[fold == 0],
            ds.test[ds.features], ids)


def load_stack(ids, y):
    path = TMP / 't026_bank.npz'
    if path.exists():
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            np.testing.assert_array_equal(archive['y'], y)
            return archive['p']
    members = (ARTIFACTS / 'logs/bank_kept.txt').read_text().split()
    assert len(members) == len(set(members)) == 71
    predictions = []
    for name in ['B0003', *members]:
        run = pd.read_parquet(ARTIFACTS / 'oof' / f'{name}.parquet').set_index('id')
        assert len(run) == 699689 and run.index.is_unique
        run = run.loc[ids]
        np.testing.assert_array_equal(run.attrition, y)
        np.testing.assert_array_equal(run.fold, np.zeros(len(y)))
        p = run.pred.to_numpy(dtype=np.float64)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        if name == 'B0003':
            print(f'Saved B0003 fold-0 AUC (original meta fit): {roc_auc_score(y, p):.12f}', flush=True)
        else:
            predictions.append(p)
    P = np.column_stack(predictions)
    np.savez(path, ids=ids, y=y, p=P)
    return P


def stack(X, y, halves):
    scores = []
    weights = []
    Z = _logit(X)
    for tr, va in (halves, halves[::-1]):
        center = Z[tr].mean(axis=0)
        lr = LogisticRegression(C=1, tol=1e-10, max_iter=2000).fit(Z[tr] - center, y[tr])
        assert lr.n_iter_[0] < lr.max_iter
        scores.append(roc_auc_score(y[va], lr.decision_function(Z[va] - center)))
        weights.append(lr.coef_[0, -1])
    return np.array(scores), np.array(weights)


def run():
    from t026_probes import PROBES

    names = sys.argv[1:] or list(PROBES)
    X_tr, y_tr, X_va, y_va, X_test, ids = load_fold()
    members = load_stack(ids, y_va)
    halves = next(StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42).split(ids, y_va))
    base, _ = stack(members, y_va, halves)
    print(f'rows train={len(y_tr)} val={len(y_va)} positives={y_va.sum()} members={members.shape[1]}', flush=True)
    print(f'71-member baseline mean={base.mean():.12f} halves={base[0]:.12f}/{base[1]:.12f}', flush=True)
    for name in names:
        path = TMP / f't026_pred_{name}.npz'
        if path.exists():
            with np.load(path) as archive:
                np.testing.assert_array_equal(archive['ids'], ids)
                p, seconds = archive['p'], archive['seconds'].item()
        else:
            start = perf_counter()
            p = PROBES[name](X_tr, y_tr, X_va, X_test)
            seconds = perf_counter() - start
            assert p.shape == y_va.shape and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            np.savez(path, ids=ids, p=p, seconds=seconds)
        plus, weight = stack(np.column_stack((members, p)), y_va, halves)
        gain = plus - base
        print(f'{name:12} auc={roc_auc_score(y_va, p):.12f} stack={plus.mean():.12f} '
              f'gain={gain.mean():+.12f} halves={gain[0]:+.12f}/{gain[1]:+.12f} '
              f'coef={weight[0]:+.6f}/{weight[1]:+.6f} seconds={seconds:.3f}', flush=True)


if __name__ == '__main__':
    run()

