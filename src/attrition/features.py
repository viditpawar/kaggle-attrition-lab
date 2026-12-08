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

from attrition.features_ext import hpvte, pair_exact, res3

GlobalStep = Callable[[pd.DataFrame, dict], pd.DataFrame]
FoldStep = Callable[[pd.DataFrame, pd.Series, list[pd.DataFrame], dict], tuple[pd.DataFrame, list[pd.DataFrame]]]


def count_encode(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Frequency of each value of each feature over train+test (label-free)."""
    for c in ctx["features"]:
        df[f"cnt_{c}"] = df.groupby(c, observed=True)[c].transform("size").astype("float32")
    return df


def _original() -> pd.DataFrame:
    from attrition import TARGET, data

    o = data._read_csv_cached("original").copy()
    o = o.drop(columns=[c for c in ("employee_id",) if c in o.columns])
    o[TARGET] = data.encode_target(o[TARGET])
    return o


def orig_te(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """H19: features learned from the ORIGINAL dataset's labels only (external; no competition labels):
    per-value attrition rate of each feature (shrunk to the original prior, m = orig_m) and the margin of
    a logistic regression fitted on the original. Safe to apply to train+test as a global step."""
    import numpy as np

    from attrition import TARGET, glm

    o = ctx.get("_original")
    if o is None:
        o = ctx["_original"] = _original()
    y = o[TARGET].to_numpy(dtype="float64")
    prior, m = y.mean(), float(ctx.get("params", {}).get("orig_m", 20.0))
    new = {}
    def key(s: pd.Series, c: str) -> pd.Series:  # float32 (train) vs float64 (original CSV) -> rounded floats
        return s.astype("float64").round(3) if c in ctx["numeric"] else s.astype(str)

    for c in ctx["features"]:
        g = pd.DataFrame({"k": key(o[c], c).to_numpy(), "y": y}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + m * prior) / (g["count"] + m)
        new[f"ote_{c}"] = key(df[c], c).map(rate).astype("float64").fillna(prior).to_numpy(dtype="float32")
    cols = [c for c in ctx["features"] if c in o.columns]
    lr = glm.pipeline(o[cols], ctx["categorical"], C=1.0, seed=0).fit(o[cols], y.astype(int))
    new["orig_lr"] = lr.decision_function(df[cols]).astype(np.float32)
    return df.assign(**new)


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


def _parent_key(s: pd.Series, edges) -> pd.Series:
    """Coarser level for the hierarchy: integer part for decimal columns, quantile bin for high-card integers."""
    import numpy as np

    if edges is None:
        return np.floor(s.astype("float64"))
    return pd.Series(np.searchsorted(edges, s.to_numpy(dtype="float64"), side="right"), index=s.index)


def _hier_stats(v: pd.Series, p: pd.Series, y, m: float, prior: float):
    """Return maps exact->(sum,n) and parent->rate (parent shrunk to prior)."""
    df = pd.DataFrame({"v": v.to_numpy(), "p": p.to_numpy(), "y": y})
    gp = df.groupby("p")["y"].agg(["sum", "count"])
    prate = (gp["sum"] + m * prior) / (gp["count"] + m)
    gv = df.groupby("v")["y"].agg(["sum", "count"])
    return gv, prate


def _hier_apply(v: pd.Series, p: pd.Series, gv, prate, m: float, prior: float):

    pr = p.map(prate).astype("float64").fillna(prior).to_numpy()
    s = v.map(gv["sum"]).astype("float64").fillna(0).to_numpy()
    n = v.map(gv["count"]).astype("float64").fillna(0).to_numpy()
    return ((s + m * pr) / (n + m)).astype("float32")


def te_hier(tr, y_tr, others, ctx):
    """H17: hierarchical per-value TE (exact value -> parent level -> global), plus decimal-digit TE.
    Cross-fitted (inner 5-fold) for training rows; full training-fold stats for other frames."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y_tr, dtype="float64")
    m = float(ctx.get("params", {}).get("hier_m", 20.0))
    prior = float(y.mean())
    new_tr, new_others = {}, [{} for _ in others]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=ctx.get("seed", 0)).split(np.zeros(len(y)), y))
    for c in ctx["numeric"]:
        v_tr = tr[c].astype("float64")
        decimal = bool((v_tr % 1 != 0).any())
        if decimal:
            edges = None
        elif v_tr.nunique() > 30:
            edges = np.unique(np.quantile(v_tr, np.linspace(0, 1, 21)[1:-1]))
        else:
            edges = np.array([np.inf])  # single parent: exact value shrunk straight to the global rate
        p_tr = _parent_key(v_tr, edges)
        enc = np.zeros(len(tr), dtype="float32")
        for a, b in inner:
            gv, prate = _hier_stats(v_tr.iloc[a], p_tr.iloc[a], y[a], m, prior)
            enc[b] = _hier_apply(v_tr.iloc[b], p_tr.iloc[b], gv, prate, m, prior)
        new_tr[f"teh_{c}"] = enc
        gv, prate = _hier_stats(v_tr, p_tr, y, m, prior)
        for i, o in enumerate(others):
            v_o = o[c].astype("float64")
            new_others[i][f"teh_{c}"] = _hier_apply(v_o, _parent_key(v_o, edges), gv, prate, m, prior)
        if decimal:  # decimal digit as its own (flat) encoded feature
            d_tr = np.round(v_tr * 10).astype("int64") % 10
            one = pd.Series(0, index=d_tr.index)
            dig = np.zeros(len(tr), dtype="float32")
            for a, b in inner:
                gv, prate = _hier_stats(d_tr.iloc[a], one.iloc[a], y[a], m, prior)
                dig[b] = _hier_apply(d_tr.iloc[b], one.iloc[b], gv, prate, m, prior)
            new_tr[f"ted_{c}"] = dig
            gv, prate = _hier_stats(d_tr, one, y, m, prior)
            for i, o in enumerate(others):
                d_o = np.round(o[c].astype("float64") * 10).astype("int64") % 10
                new_others[i][f"ted_{c}"] = _hier_apply(d_o, pd.Series(0, index=d_o.index), gv, prate, m, prior)
    tr = tr.assign(**new_tr)
    others = [o.assign(**d) for o, d in zip(others, new_others, strict=True)]
    return tr, others


def _binned(tr: pd.DataFrame, others: list[pd.DataFrame], cols: list[str], numeric: list[str], n_bins: int):
    """Quantile-bin numerics (edges from training rows only); categoricals keep their codes."""
    import numpy as np

    out_tr, out_o = {}, [{} for _ in others]
    for c in cols:
        if c in numeric and tr[c].nunique() > n_bins:
            edges = np.unique(np.quantile(tr[c].astype("float64"), np.linspace(0, 1, n_bins + 1)[1:-1]))
            out_tr[c] = np.searchsorted(edges, tr[c].to_numpy(dtype="float64"), side="right")
            for i, o in enumerate(others):
                out_o[i][c] = np.searchsorted(edges, o[c].to_numpy(dtype="float64"), side="right")
        else:
            out_tr[c] = tr[c].astype(str).to_numpy()
            for i, o in enumerate(others):
                out_o[i][c] = o[c].astype(str).to_numpy()
    return pd.DataFrame(out_tr, index=tr.index), [pd.DataFrame(d, index=o.index) for d, o in zip(out_o, others, strict=True)]


def screen_pairs(B: pd.DataFrame, y, k: int, min_cell: int = 50) -> list[tuple[str, str]]:
    """Rank feature pairs by deviation of cell rates from the additive (log-odds) expectation. Training rows only."""
    import itertools

    import numpy as np

    y = np.asarray(y, dtype="float64")
    p0 = y.mean()
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
    marg = {c: pd.Series(y).groupby(B[c].to_numpy()).mean() for c in B.columns}
    scores = []
    for a, b in itertools.combinations(B.columns, 2):
        g = pd.DataFrame({"a": B[a].to_numpy(), "b": B[b].to_numpy(), "y": y}).groupby(["a", "b"])["y"].agg(["sum", "count"])
        g = g[g["count"] >= min_cell]
        if g.empty:
            continue
        ia, ib = g.index.get_level_values(0), g.index.get_level_values(1)
        z = lg(marg[a].reindex(ia).to_numpy()) + lg(marg[b].reindex(ib).to_numpy()) - lg(p0)
        exp = 1 / (1 + np.exp(-z))
        obs = g["sum"].to_numpy() / g["count"].to_numpy()
        chi = float((g["count"].to_numpy() * (obs - exp) ** 2 / (exp * (1 - exp))).sum())
        dof = max(len(g) - 1, 1)
        scores.append(((chi - dof) / np.sqrt(2 * dof), a, b))  # standardized excess chi-square
    scores.sort(reverse=True)
    return [(a, b) for _, a, b in scores[:k]]


def te_pair_auto(tr, y_tr, others, ctx):
    """H15: pairs screened INSIDE the training fold, then cross-fitted TE on binned pair keys."""
    prm = ctx.get("params", {})
    k, n_bins = int(prm.get("pair_k", 10)), int(prm.get("pair_bins", 16))
    cols = list(ctx["features"])
    B_tr, B_o = _binned(tr, others, cols, ctx["numeric"], n_bins)
    pairs = screen_pairs(B_tr, y_tr, k)
    ctx.setdefault("_screened_pairs", []).append(pairs)
    groups = {f"{a}__{b}": [a, b] for a, b in pairs}
    tr_enc, enc = _target_encode(B_tr, y_tr, B_o, groups, ctx, "te2_")
    names = [f"te2_{n}" for n in groups]
    tr = tr.assign(**{n: tr_enc[n].to_numpy() for n in names})
    others = [o.assign(**{n: e[n].to_numpy() for n in names}) for o, e in zip(others, enc, strict=True)]
    return tr, others


GLOBAL_STEPS: dict[str, GlobalStep] = {"count": count_encode, "orig_te": orig_te}
FOLD_STEPS: dict[str, FoldStep] = {"te_num": te_num, "te_cat": te_cat, "te_pair": te_pair, "te_hier": te_hier,
                                 "te_pair_auto": te_pair_auto,
                                 "hpvte": hpvte, "pair_exact": pair_exact, "res3": res3}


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
