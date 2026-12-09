"""T030 pilot: TabPFN with a stratified context from folds 1-4, predicting fold-0 rows."""
import sys
import time

import numpy as np
import torch
from tabpfn import TabPFNClassifier

from attrition import data
from attrition.cv import load_folds

sys.path.insert(0, "scripts/pilots")
from fold0_addone import addone, load_fold0  # noqa: E402

ctx_n, n_query, n_est = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ds = data.load(with_original=False)
fold = np.asarray(load_folds("skf_k5_s42", ds.train["id"]))
X = ds.train[ds.features].copy()
for c in ds.categorical:
    X[c] = X[c].cat.codes
X = X.astype("float32")
y = ds.train["attrition"].to_numpy()
rng = np.random.default_rng(0)
tr = np.where(fold != 0)[0]
pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
k1 = int(round(ctx_n * y[tr].mean()))
ctx = np.r_[rng.choice(pos, k1, replace=False), rng.choice(neg, ctx_n - k1, replace=False)]
oof0, runs = load_fold0()
id2row = {v: i for i, v in enumerate(ds.train["id"].to_numpy())}
q_all = np.array([id2row[i] for i in oof0["id"].to_numpy()])
sel = np.arange(len(q_all)) if n_query <= 0 else rng.choice(len(q_all), n_query, replace=False)
t = time.time()
clf = TabPFNClassifier(n_estimators=n_est, device="cuda", random_state=0, ignore_pretraining_limits=True, memory_saving_mode=True, categorical_features_indices=[ds.features.index(c) for c in ds.categorical])
clf.fit(X.iloc[ctx], y[ctx])
p = np.concatenate([clf.predict_proba(X.iloc[q_all[sel[i:i + 20000]]])[:, 1] for i in range(0, len(sel), 20000)])
dt = time.time() - t
print(f"ctx={ctx_n} query={len(sel)} n_est={n_est}: {dt:.0f}s, peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
r = addone(oof0.iloc[sel].reset_index(drop=True), runs, p)
print({k: round(v, 6) for k, v in r.items()})
np.save(f"artifacts/logs/tabpfn_f0_ctx{ctx_n}_q{len(sel)}.npy", np.c_[sel, p])
