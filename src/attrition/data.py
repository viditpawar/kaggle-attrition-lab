"""Loading competition + original data with a parquet cache and consistent dtypes."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from attrition import ID, TARGET, paths

POSITIVE = {"yes", "true", "1", "1.0"}
NEGATIVE = {"no", "false", "0", "0.0"}


def encode_target(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype("int8")
    low = s.astype(str).str.strip().str.lower()
    unknown = set(low.unique()) - POSITIVE - NEGATIVE
    if unknown:
        raise ValueError(f"unexpected target values: {sorted(unknown)[:5]}")
    return low.isin(POSITIVE).astype("int8")


def _read_csv_cached(key: str) -> pd.DataFrame:
    manifest = json.loads(paths.manifest_path().read_text(encoding="utf-8")) if paths.manifest_path().exists() else {}
    entry = manifest.get(key)
    src = paths.data_root() / entry["path"] if entry else None
    if src is None:
        rel = {"train": "raw/train.csv", "test": "raw/test.csv", "sample_submission": "raw/sample_submission.csv",
               "original": "external/original/employee_attrition_hr_2026.csv"}[key]
        src = paths.data_root() / rel
    tag = entry["sha256"][:10] if entry else "nomanifest"
    cache = paths.processed() / f"{key}_{tag}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(src)
    df.to_parquet(cache, index=False)
    return df


@dataclass
class Dataset:
    train: pd.DataFrame          # features + ID + TARGET (0/1)
    test: pd.DataFrame           # features + ID
    original: pd.DataFrame | None  # features + TARGET, no ID
    features: list[str]
    categorical: list[str]
    numeric: list[str]


def load(with_original: bool = True) -> Dataset:
    train = _read_csv_cached("train").copy()
    test = _read_csv_cached("test").copy()
    train[TARGET] = encode_target(train[TARGET])

    original = None
    if with_original and paths.original_csv().exists():
        original = _read_csv_cached("original").copy()
        original = original.drop(columns=[c for c in ("employee_id",) if c in original.columns])
        original[TARGET] = encode_target(original[TARGET])

    features = [c for c in train.columns if c not in (ID, TARGET)]
    # pandas>=3 uses a dedicated string dtype, so test for "string-like or bool" rather than `object`.
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])
                   or pd.api.types.is_bool_dtype(train[c])]
    numeric = [c for c in features if c not in categorical]

    # Shared categorical dtype across train/test/original so codes are aligned everywhere.
    frames = [train, test] + ([original] if original is not None else [])
    for c in categorical:
        cats = sorted(set().union(*[set(f[c].dropna().astype(str).unique()) for f in frames if c in f]))
        dtype = pd.CategoricalDtype(cats)
        for f in frames:
            if c in f:
                f[c] = f[c].astype(str).where(f[c].notna(), np.nan).astype(dtype)
    for c in numeric:
        for f in frames:
            if c in f and f[c].dtype == np.float64:
                f[c] = f[c].astype(np.float32)
    return Dataset(train, test, original, features, categorical, numeric)
