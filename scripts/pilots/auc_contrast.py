"""T031 pilot (Codex method review #1): direct-AUC fit of one family contrast on top of B0003, fold 0, held-half both directions.
b = B0003 OOF logit; d = mean logit of B0003's class-conditional autoregressive members − b. Score b + βd with β chosen on the fit half
by (a) exact-AUC grid search, (b) log-loss LR on [b, d]; evaluate exact AUC on the other half. Stop if mean lift ≤ +2e-5, either half
loses to b, or the AUC fit does not beat the log-loss fit."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from attrition import ensemble, evaluate

AR = ["Xqiu_gentf_v3", "Xqiu_gentf_v4_swiglu", "Xdim_m018_r1b_causal", "Xdim_m019_r1b_causal_rev", "Xdim_m021_r1b_causal_csv_order"]

import sys

FOLDS = [int(f) for f in sys.argv[1:]] or [0]
ALL, _ = ensemble.load(["B0003", *AR])
grid = np.linspace(-0.5, 0.5, 201)
for fold, seed in ((f, s) for f in FOLDS for s in (0, 1, 2)):
    oof = ALL[ALL["fold"].to_numpy() == fold].reset_index(drop=True)
    y = oof["attrition"].to_numpy()
    b = ensemble._logit(oof["B0003"].to_numpy())
    d = ensemble._logit(oof[AR].to_numpy()).mean(axis=1) - b
    half = np.random.default_rng(seed).random(len(y)) < 0.5
    res = []
    for fit in (half, ~half):
        ev = ~fit
        auc_fit = [evaluate.auc(y[fit], b[fit] + g * d[fit]) for g in grid]
        beta = grid[int(np.argmax(auc_fit))]
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(np.c_[b, d][fit], y[fit])
        base = evaluate.auc(y[ev], b[ev])
        res.append((beta, evaluate.auc(y[ev], b[ev] + beta * d[ev]) - base, evaluate.auc(y[ev], lr.decision_function(np.c_[b, d][ev])) - base))
    r = np.array(res)
    print(f"fold {fold} seed {seed}: beta_auc {r[:, 0].round(4).tolist()} lift_auc {r[:, 1].round(7).tolist()} mean {r[:, 1].mean():+.7f} "
          f"| lift_logloss {r[:, 2].round(7).tolist()} mean {r[:, 2].mean():+.7f}")
