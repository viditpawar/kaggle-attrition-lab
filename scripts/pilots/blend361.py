"""T041 last check: fixed 50/50 blend of B0023 with Anshuman's fold-nested stacks (equal-weight variants chosen by name, not score)."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from attrition.evaluate import auc  # noqa: E402

ds = data.load(with_original=False)
sub = lambda r: pd.read_csv(f"submissions/{r}.csv").set_index("id")["attrition"]  # noqa: E731
lg = lambda p: np.log(p / (1 - p))  # noqa: E731
Y = np.load("artifacts/logs/y1231.npz")
y, f, ids, tid = Y["y"], Y["f"], Y["id"], Y["tid"]
import glob  # noqa: E402


def art(r):
    o = pd.read_parquet(glob.glob(f"artifacts/oof/{r}*.parquet")[0])
    c = [c for c in o.columns if c not in ("id", "fold", "attrition", "y", "target")][-1]
    return lg(np.clip(o.set_index("id")[c].loc[ids].to_numpy(float), 1e-7, 1 - 1e-7))


Z = np.load("artifacts/logs/an361.npz")
tr0, te0 = ds.train["id"].to_numpy(), ds.test["id"].to_numpy()
ro, rt = pd.Index(tr0).get_indexer(ids), pd.Index(te0).get_indexer(tid)
sc = {}
for nm, ks in {"ABCeq": ["MetaBlend_ABC_Equal"], "Group12": ["Anchored359_Group12_FFT"], "Stage1": ["Stage1Global"]}.items():
    o = sum(Z[f"{t}|{k}|o"][ro].astype(float) / Z[f"{t}|{k}|t"].std() for t in ("rg", "rl") for k in ks)
    t_ = sum(Z[f"{t}|{k}|t"][rt].astype(float) / Z[f"{t}|{k}|t"].std() for t in ("rg", "rl") for k in ks)
    sc[nm] = (o, t_)
P = {r: (art(r), lg(sub(r).loc[tid].to_numpy())) for r in ("B0023", "B0024", "B0018")}
fr = lambda r: r.rank() if hasattr(r, "rank") else pd.Series(r).rank().to_numpy()  # noqa: E731
tr, te = ds.train.set_index("id").loc[ids], ds.test.set_index("id").loc[tid]
Xa, Xb = [], []
for c in te.columns:
    if pd.api.types.is_numeric_dtype(tr[c]):
        Xa.append(tr[c].to_numpy(np.float32)); Xb.append(te[c].to_numpy(np.float32))
    else:
        lv = pd.Index(sorted(te[c].astype(str).unique()))
        Xa.append(lv.get_indexer(tr[c].astype(str)).astype(np.float32)); Xb.append(lv.get_indexer(te[c].astype(str)).astype(np.float32))
fa = lambda p: np.array([auc(y[f == k], p[f == k]) for k in range(5)])  # noqa: E731
for r, (o, t_) in P.items():
    print(r, round(auc(y, o), 6), "corr with ABCeq oof/test", [round(np.corrcoef(a, b)[0, 1], 5) for a, b in ((o, sc["ABCeq"][0]), (t_, sc["ABCeq"][1]))])
for r in ("B0023", "B0024"):
    po, pt = P[r]
    for nm, (o, t_) in sc.items():
        s = pt.std() / t_.std()
        o2, t2 = (o - t_.mean()) * s + pt.mean(), (t_ - t_.mean()) * s + pt.mean()
        d, dt = (o2 - po) / 2, (t2 - pt) / 2
        m = lgb.train({"objective": "l2", "num_leaves": 63, "learning_rate": .1, "min_data_in_leaf": 100, "feature_fraction": .7, "verbose": -1, "num_threads": 12},
                      lgb.Dataset(np.column_stack(Xb + [pt]), dt / dt.std()), 150)
        c_ = m.predict(np.column_stack(Xa + [po])) * dt.std()
        q = 1 / (1 + np.exp(-po)); B = np.c_[np.ones(len(y)), po]
        e = d - c_; e = e - B @ np.linalg.lstsq(B, e, rcond=None)[0]
        v = (e**2 * q * (1 - q)).sum(); num = (e * (y - q)).sum(); a0 = auc(y, po)
        print(f"{r}+{nm:<8} alone {auc(y, o):.6f} blend {auc(y, po + d):.6f} gain {(auc(y, po+d)-a0)*1e6:+.0f}e-6 folds {np.round((fa(po+d)-fa(po))*1e6).astype(int)} "
              f"copy {(auc(y, po+c_)-a0)*1e6:+.0f} leftover z {num/np.sqrt(v):.1f} slope {num/v:.2f} sdR {d.std()/dt.std():.3f}", flush=True)
