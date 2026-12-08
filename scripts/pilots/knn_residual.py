"""T023 frozen test (Codex T022 #1): logit += 0.25 * mean residual (y - p) of 32 nearest reference rows.
Distance: standardized numerics + categorical mismatch (one-hot / sqrt 2). Reference rows = other folds; queries = 30k
random rows per fold. Placebo: reference residuals permuted within base-risk deciles (20 repeats). Accept only if the real
gain beats >= 19/20 placebos on BOTH fold schemes and is > 0 on >= 4/5 folds."""
import sys

import numpy as np
import pandas as pd
import torch

from attrition import data, ensemble, evaluate

run, K, W, NQ = sys.argv[1], 32, 0.25, 30000
ds = data.load(with_original=False)
oof, _ = ensemble.load([run])
assert (oof["id"].to_numpy() == ds.train["id"].to_numpy()).all()
y, fold, p = oof["attrition"].to_numpy(), oof["fold"].to_numpy(), np.clip(oof[run].to_numpy(), 1e-6, 1 - 1e-6)
num = ds.train[ds.numeric].astype("float32")
parts = [((num - num.mean()) / num.std()).to_numpy()]
parts += [pd.get_dummies(ds.train[c].astype(str)).to_numpy(np.float32) / np.sqrt(2) for c in ds.categorical]
X = torch.tensor(np.hstack(parts), dtype=torch.float32, device="cuda")
res = y - p
z = np.log(p / (1 - p))
dec = pd.qcut(p, 10, labels=False)
rng = np.random.default_rng(0)
gains, plac = [], []
for k in range(5):
    ref = np.where(fold != k)[0]
    q = rng.choice(np.where(fold == k)[0], NQ, replace=False)
    R = X[ref]
    rn = (R * R).sum(1)
    nb = []
    for i in range(0, NQ, 250):
        Q = X[q[i:i + 250]]
        d = rn[None, :] - 2 * Q @ R.T
        nb.append(torch.topk(d, K, dim=1, largest=False).indices.cpu().numpy())
    nb = ref[np.vstack(nb)]
    base = evaluate.auc(y[q], z[q])
    gain = lambda r: evaluate.auc(y[q], z[q] + W * r[nb].mean(1)) - base  # noqa: E731
    g = gain(res)
    ps = []
    for _ in range(20):
        rp = res.copy()
        for d_ in range(10):
            idx = ref[dec[ref] == d_]
            rp[idx] = rng.permutation(res[idx])
        ps.append(gain(rp))
    gains.append(g)
    plac.append(ps)
    print(f"{run} fold {k}: real {g:+.6f} | placebo mean {np.mean(ps):+.6f} max {np.max(ps):+.6f} | beats {int((g > np.array(ps)).sum())}/20", flush=True)
print(f"{run}: mean real {np.mean(gains):+.6f}, folds>0 {sum(g > 0 for g in gains)}/5, mean placebo {np.mean(plac):+.6f}")
