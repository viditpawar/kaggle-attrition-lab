"""5-fold OOF + test predictions of Codex T026's class-conditional Gaussian copula -> artifacts as run P_copula."""
import sys

import numpy as np
import pandas as pd

from attrition import data, paths
from attrition.cv import load_folds

sys.path.insert(0, "scripts/pilots")
from t026_probes import copula  # noqa: E402

ds = data.load(with_original=False)
fold = np.asarray(load_folds("skf_k5_s42", ds.train["id"]))
X, y = ds.train[ds.features], ds.train["attrition"].to_numpy()
oof, test = np.zeros(len(y)), np.zeros(len(ds.test))
for f in range(5):
    tr, va = fold != f, fold == f
    oof[va] = copula(X[tr], y[tr], X[va], None)
    test += np.log(np.clip(copula(X[tr], y[tr], ds.test[ds.features], None), 1e-9, 1)) / 5
pd.DataFrame({"id": ds.train["id"], "attrition": y, "fold": fold, "pred": oof}).to_parquet(
    paths.artifact_dir("oof") / "P_copula.parquet", index=False)
pd.DataFrame({"id": ds.test["id"], "pred": np.exp(test)}).to_parquet(paths.artifact_dir("test") / "P_copula.parquet", index=False)
