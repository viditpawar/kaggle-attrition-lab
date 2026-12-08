"""Cross-fitted log-odds encoders for the E0023 feature family."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold


def _splits(y, ctx):
    return StratifiedKFold(5, shuffle=True, random_state=ctx.get("seed", 0)).split(y, y)


def _cross_fit(tr, y_tr, others, ctx, encode):
    """Each fit learns its own schema. Inactive interactions have a residual of zero."""
    y = np.asarray(y_tr, dtype=np.float64)
    raw = tr[ctx["features"]]
    encoded = defaultdict(lambda: np.zeros(len(tr), dtype=np.float32))
    for fit, holdout in _splits(y, ctx):
        (block,) = encode(raw.iloc[fit], y[fit], [raw.iloc[holdout]], ctx)
        for name, values in block.items():
            encoded[name][holdout] = values

    other_blocks = encode(raw, y, [o[ctx["features"]] for o in others], ctx) if others else []
    names = sorted(encoded.keys() | {name for block in other_blocks for name in block})
    frames = [tr, *others]
    blocks = [encoded, *other_blocks]
    result = [
        pd.concat([frame.drop(columns=frame.columns.intersection(names)),
                   pd.DataFrame({name: block.get(name, 0.0) for name in names},
                                index=frame.index, dtype=np.float32)], axis=1)
        for frame, block in zip(frames, blocks, strict=True)
    ]
    return result[0], result[1:]


def _log_odds(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def _exact(values):
    codes, levels = pd.factorize(values[0], use_na_sentinel=False)
    index = pd.Index(levels)
    return [codes + 1, *(index.get_indexer(v) + 1 for v in values[1:])], len(index) + 1


def _quantiles(values, n_bins):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return np.empty(0)
    return np.unique(np.quantile(finite, np.arange(1, n_bins) / n_bins))


def _bin(values, edges):
    return [np.where(np.isfinite(v), np.searchsorted(edges, v, side="right") + 1, 0) for v in values]


def _numeric_values(frames, col):
    return [frame[col].to_numpy(dtype=np.float64, na_value=np.nan) for frame in frames]


def _shrink(keys, size, y, parent, m):
    counts = np.bincount(keys[0], minlength=size)
    sums = np.bincount(keys[0], weights=y, minlength=size)
    weight = np.divide(counts, counts + m, out=np.zeros(size), where=counts > 0)
    empirical = _log_odds(sums / np.maximum(counts, 1))
    return [base + weight[k] * (empirical[k] - base) for k, base in zip(keys[1:], parent, strict=True)]


def _value_logits(frames, col, y, prior, m, numeric):
    exact, size = _exact([frame[col] for frame in frames])
    parent = [prior] * (len(frames) - 1)
    if numeric:
        values = _numeric_values(frames, col)
        finite = values[0][np.isfinite(values[0])]
        if np.any(finite != np.floor(finite)):
            integer = [np.floor(v) for v in values]
            edges = _quantiles(integer[0], 4)
            parent = _shrink(_bin(integer, edges), len(edges) + 2, y, parent, m)
            integer_keys, integer_size = _exact(integer)
            parent = _shrink(integer_keys, integer_size, y, parent, m)
        else:
            # These quantile grids nest, even after dropping duplicate edges.
            for n_bins in (4, 16, 64):
                edges = _quantiles(values[0], n_bins)
                parent = _shrink(_bin(values, edges), len(edges) + 2, y, parent, m)
    return _shrink(exact, size, y, parent, m)


def _hpvte(fr, y, others, ctx):
    m = float(ctx.get("params", {}).get("hpvte_m", 20))
    prior = _log_odds(y.mean())
    blocks = [{} for _ in others]
    for col in ctx["numeric"]:
        logits = _value_logits([fr, *others], col, y, prior, m, numeric=True)
        for block, values in zip(blocks, logits, strict=True):
            block[f"hp_{col}"] = values
    return blocks


def hpvte(tr, y_tr, others, ctx):
    """Shrink exact-value logits toward increasingly coarse, training-fitted parent logits."""
    return _cross_fit(tr, y_tr, others, ctx, _hpvte)


def _tokenize(frames, numeric=()):
    tokens = [{} for _ in frames]
    sizes = {}
    for col in frames[0]:
        values = [frame[col] for frame in frames]
        if col in numeric and values[0].nunique() > 8:
            nums = _numeric_values(frames, col)
            edges = _quantiles(nums[0], 8)
            keys, sizes[col] = _bin(nums, edges), len(edges) + 2
        else:
            keys, sizes[col] = _exact(values)
        for block, key in zip(tokens, keys, strict=True):
            block[col] = key
    return tokens, sizes


def _cells(tokens, values):
    # Dense counting for small token spaces, factorization for sparse exact pairs.
    if tokens.max() <= len(tokens):
        counts = np.bincount(tokens)
        cells = np.flatnonzero(counts)
        return cells, counts[cells], np.bincount(tokens, weights=values)[cells]
    codes, cells = pd.factorize(tokens)
    return cells, np.bincount(codes), np.bincount(codes, weights=values)


def _lookup(tokens, cells, values):
    return pd.Series(values, index=cells).reindex(tokens, fill_value=0.0).to_numpy()


def _pair_screen(tokens, sizes, y, k, m):
    """Rank by excess Pearson chi-square against smoothed additive marginal logits.

    Require 20 observations per screening cell. For selected pairs the encoding
    also uses smaller observed cells, with count-dependent shrinkage.
    """
    prior = _log_odds(y.mean())
    marginals = {}
    for col, keys in tokens.items():
        counts = np.bincount(keys, minlength=sizes[col])
        sums = np.bincount(keys, weights=y, minlength=sizes[col])
        p0 = expit(prior)
        rates = np.divide(sums + m * p0, counts + m, out=np.full(len(counts), p0), where=counts > 0)
        marginals[col] = _log_odds(rates)

    scores = []
    for a, b in combinations(tokens, 2):
        width = sizes[b]
        cells, n, sums = _cells(tokens[a] * width + tokens[b], y)
        mask = n >= 20
        if not mask.any():
            continue
        z = marginals[a][cells[mask] // width] + marginals[b][cells[mask] % width] - prior
        p = expit(z)
        chi = np.sum(n[mask] * (sums[mask] / n[mask] - p) ** 2 / (p * (1 - p)))
        dof = max(int(mask.sum()) - 1, 1)
        scores.append(((chi - dof) / np.sqrt(2 * dof), a, b))
    return [(a, b) for _, a, b in sorted(scores, reverse=True)[:k]], marginals, prior


def _pair_exact(fr, y, others, ctx):
    params = ctx.get("params", {})
    k, m = int(params.get("pair_k", 24)), float(params.get("pair_m", 50))
    (fit, *transforms), sizes = _tokenize([fr, *others])
    pairs, marginals, prior = _pair_screen(fit, sizes, y, k, m)
    blocks = [{} for _ in others]
    for a, b in pairs:
        width = sizes[b]
        cells, n, sums = _cells(fit[a] * width + fit[b], y)
        additive = marginals[a][cells // width] + marginals[b][cells % width] - prior
        residual = n / (n + m) * (_log_odds(sums / n) - additive)
        for block, tokens in zip(blocks, transforms, strict=True):
            block[f"px_{a}__{b}"] = _lookup(tokens[a] * width + tokens[b], cells, residual)
    return blocks


def pair_exact(tr, y_tr, others, ctx):
    """Encode exact pair cells as shrunken departures from additive log odds."""
    return _cross_fit(tr, y_tr, others, ctx, _pair_exact)


def _additive_residuals(fr, y, ctx):
    """Out-of-sample logistic working residuals on the margin scale."""
    m = float(ctx.get("params", {}).get("hpvte_m", 20))
    numeric = set(ctx["numeric"])
    prob = np.empty(len(y))
    for fit, holdout in _splits(y, ctx):
        y_fit = y[fit]
        prior = _log_odds(y_fit.mean())
        margin = np.full(len(holdout), prior)
        frames = [fr.iloc[fit], fr.iloc[holdout]]
        for col in fr:
            (values,) = _value_logits(frames, col, y_fit, prior, m, col in numeric)
            margin += values - prior
        prob[holdout] = np.clip(expit(margin), 0.05, 0.95)
    return (y - prob) / (prob * (1 - prob))


def _triple_key(tokens, sizes, a, b, c):
    return (tokens[a] * sizes[b] + tokens[b]) * sizes[c] + tokens[c]


def _res3(fr, y, others, ctx):
    params = ctx.get("params", {})
    k, top = int(params.get("pair_k", 24)), int(params.get("res3_m", 10))
    (fit, *transforms), sizes = _tokenize([fr, *others], ctx["numeric"])
    pairs, _, _ = _pair_screen(fit, sizes, y, k, float(params.get("pair_m", 50)))
    triples = {tuple(sorted((a, b, c))) for a, b in pairs for c in fr if c not in (a, b)}
    blocks = [{} for _ in others]
    if not triples:
        return blocks

    residuals = _additive_residuals(fr, y, ctx)
    centered = residuals - residuals.mean()
    variance = max(centered.var(), 1e-12)
    scores = []
    for a, b, c in triples:
        _, n, sums = _cells(_triple_key(fit, sizes, a, b, c), centered)
        mask = n >= 20
        if not mask.any():
            continue
        # Excess between-cell residual variation (in units of global row variance).
        chi = np.sum(sums[mask] ** 2 / n[mask]) / variance
        dof = max(int(mask.sum()) - 1, 1)
        scores.append(((chi - dof) / np.sqrt(2 * dof), a, b, c))

    for _, a, b, c in sorted(scores, reverse=True)[:top]:
        cells, n, sums = _cells(_triple_key(fit, sizes, a, b, c), residuals)
        for block, tokens in zip(blocks, transforms, strict=True):
            block[f"r3_{a}__{b}__{c}"] = _lookup(_triple_key(tokens, sizes, a, b, c), cells, sums / (n + 100))
    return blocks


def res3(tr, y_tr, others, ctx):
    """Screen binned triples and encode their shrunken mean additive-model residual."""
    return _cross_fit(tr, y_tr, others, ctx, _res3)
