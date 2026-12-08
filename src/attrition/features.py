"""Feature steps.

Two kinds, chosen per experiment in `features.steps`:
- GLOBAL steps: label-free, applied to the concatenation of train+test(+original). Safe by construction
  (they never see the target). Example: frequency counts.
- FOLD steps: may use the target; fitted on the training part of each fold only, then applied to the
  validation fold, test and (if used) original rows. Signature: fn(tr, y_tr, others) -> (tr, others).

Every new step must keep `tests/test_leakage.py` green (shuffled target -> AUC ~ 0.5).
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

GlobalStep = Callable[[pd.DataFrame, dict], pd.DataFrame]
FoldStep = Callable[[pd.DataFrame, pd.Series, list[pd.DataFrame], dict], tuple[pd.DataFrame, list[pd.DataFrame]]]


def count_encode(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Frequency of each value of each feature over train+test (label-free)."""
    for c in ctx["features"]:
        df[f"cnt_{c}"] = df.groupby(c, observed=True)[c].transform("size").astype("float32")
    return df


GLOBAL_STEPS: dict[str, GlobalStep] = {"count": count_encode}
FOLD_STEPS: dict[str, FoldStep] = {}


def apply_global(df: pd.DataFrame, steps: list[str], ctx: dict) -> pd.DataFrame:
    for s in steps:
        if s in GLOBAL_STEPS:
            df = GLOBAL_STEPS[s](df, ctx)
    return df


def apply_fold(tr: pd.DataFrame, y_tr: pd.Series, others: list[pd.DataFrame], steps: list[str], ctx: dict):
    for s in steps:
        if s in FOLD_STEPS:
            tr, others = FOLD_STEPS[s](tr, y_tr, others, ctx)
    return tr, others


def validate_steps(steps: list[str]) -> None:
    unknown = [s for s in steps if s not in GLOBAL_STEPS and s not in FOLD_STEPS]
    if unknown:
        raise ValueError(f"unknown feature steps: {unknown}")
