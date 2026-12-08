"""Fold assignment, created once per scheme and saved by id. Never regenerate an existing scheme.

    uv run python -m attrition.cv create --k 5 --seed 42      # -> data/processed/folds/skf_k5_s42.parquet
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from attrition import ID, TARGET, paths


def scheme_name(k: int, seed: int) -> str:
    return f"skf_k{k}_s{seed}"


def make_folds(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    folds = np.full(len(df), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(skf.split(np.zeros(len(df)), df[TARGET].to_numpy())):
        folds[va] = f
    return pd.DataFrame({ID: df[ID].to_numpy(), "fold": folds})


def create(k: int, seed: int, force: bool = False) -> pd.DataFrame:
    from attrition.data import load

    path = paths.folds_path(scheme_name(k, seed))
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; fold schemes are immutable (use a new seed/name instead)")
    path.parent.mkdir(parents=True, exist_ok=True)
    folds = make_folds(load(with_original=False).train, k, seed)
    folds.to_parquet(path, index=False)
    return folds


def load_folds(name: str, ids: pd.Series) -> np.ndarray:
    """Fold index aligned to `ids` order. Fails loudly if ids don't match the scheme."""
    folds = pd.read_parquet(paths.folds_path(name)).set_index(ID)["fold"]
    out = folds.reindex(ids.to_numpy())
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} ids missing from fold scheme {name}")
    return out.to_numpy().astype(np.int8)


def folds_sha(name: str) -> str:
    return hashlib.sha256(paths.folds_path(name).read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["create"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    f = create(args.k, args.seed)
    print(f"{scheme_name(args.k, args.seed)}: {len(f)} rows, sizes={f['fold'].value_counts().sort_index().tolist()}")


if __name__ == "__main__":
    main()
