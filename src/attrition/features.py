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


def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = df[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + "|" + df[c].astype(str)
    return out


def _target_encode(tr, y_tr, others, groups: dict[str, list[str]], ctx, prefix: str):
    """Cross-fitted TE: training rows get inner-CV encodings (sklearn TargetEncoder.fit_transform),
    other frames get the encoder fitted on all training rows of the fold."""
    import numpy as np
    from sklearn.preprocessing import TargetEncoder

    names = list(groups)
    k_tr = pd.DataFrame({n: _key(tr, groups[n]) for n in names})
    enc = TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=ctx.get("seed", 0))
    e_tr = enc.fit_transform(k_tr, np.asarray(y_tr))
    tr = tr.assign(**{f"{prefix}{n}": e_tr[:, i].astype("float32") for i, n in enumerate(names)})
    new_others = []
    for o in others:
        e_o = enc.transform(pd.DataFrame({n: _key(o, groups[n]) for n in names}))
        new_others.append(o.assign(**{f"{prefix}{n}": e_o[:, i].astype("float32") for i, n in enumerate(names)}))
    return tr, new_others


def te_num(tr, y_tr, others, ctx):
    """H05: numeric columns treated as categories (per-value target rate)."""
    return _target_encode(tr, y_tr, others, {c: [c] for c in ctx["numeric"]}, ctx, "te_")


def te_cat(tr, y_tr, others, ctx):
    return _target_encode(tr, y_tr, others, {c: [c] for c in ctx["categorical"]}, ctx, "te_")


def te_pair(tr, y_tr, others, ctx):
    """H11: pairwise TE for the pairs listed in features.params.pairs (default: none)."""
    pairs = ctx.get("params", {}).get("pairs", [])
    return _target_encode(tr, y_tr, others, {f"{a}__{b}": [a, b] for a, b in pairs}, ctx, "te2_")


GLOBAL_STEPS: dict[str, GlobalStep] = {"count": count_encode}
FOLD_STEPS: dict[str, FoldStep] = {"te_num": te_num, "te_cat": te_cat, "te_pair": te_pair}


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
