"""T041 test 3. d = increment a publisher's members add to the stack. Learn g(x) ~ d on TEST rows, apply to TRAIN rows.
slopeF = regression of d_oof on g(x): 1 if OOF and test are the same function of x (test files consistent).
gainF  = OOF gain of ref + g(x) [part of the gain carried by a function of x]; slopeR = calibration slope of the leftover d_oof - g(x)
(honest fold/seed noise -> ~0 or below; label leakage lives here -> > 0)."""
import sys

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from gramlib import *  # noqa: E402,F403

ds = data.load(with_original=False)
tr, te = ds.train.set_index("id").loc[Y["id"]], ds.test.set_index("id").loc[Y["tid"]]
feats = [c for c in te.columns if c != "attrition"]
Xa, Xb = tr[feats].copy(), te[feats].copy()
for c in feats:
    if not np.issubdtype(np.asarray(Xa[c].dtype.type(0) if hasattr(Xa[c].dtype, "type") and np.issubdtype(Xa[c].dtype if isinstance(Xa[c].dtype, np.dtype) else object, np.number) else "x").dtype, np.number):
        cats = sorted(set(Xa[c].astype(str)) | set(Xb[c].astype(str)))
        Xa[c] = pd.Categorical(Xa[c].astype(str), cats).codes
        Xb[c] = pd.Categorical(Xb[c].astype(str), cats).codes
Xa, Xb = Xa.to_numpy(np.float32), Xb.to_numpy(np.float32)
pub = np.array([publisher(n) for n in names])
C = 0.003
rng = np.random.default_rng(0)
sets = {"NEW383": (np.arange(n18 + 2), B18)}
for g in ["amanatar", "superduperspacezebra", "vedant26s", "dimitriostsiakoulias", "own"]:
    sets[g] = (B18, B18[pub[B18] != g])
sets["random31_1"] = (B18, np.setdiff1d(B18, [rng.choice(len(B18), 31, replace=False) for _ in range(2)][1]))
base_ds = lgb.Dataset(Xb, free_raw_data=False, params={"max_bin": 1023, "verbose": -1}).construct()


def slope(d, p):
    q = 1 / (1 + np.exp(-p))
    d = d - d.mean()
    v = (d**2 * q * (1 - q)).sum()
    return (d * (y - q)).sum() / v, 1 / np.sqrt(v)


print(f"{'set':<22} act  R2test slopeF corrF | gainF(1x) slopeG | slopeR sdR/sdd")
for lab, (hi, lo) in sets.items():
    ph, pl = nested(hi, C), nested(lo, C)
    d, dt = ph - pl, test(hi, C) - test(lo, C)
    base_ds.set_label(dt)
    m = lgb.train({"objective": "l2", "num_leaves": 63, "learning_rate": 0.1, "min_data_in_leaf": 100, "feature_fraction": 0.6,
                   "max_bin": 1023, "verbose": -1, "num_threads": 12}, base_ds, 250)
    g, gt = m.predict(Xa), m.predict(Xb)
    r2 = 1 - ((dt - gt) ** 2).mean() / dt.var()
    sF = np.polyfit(g, d, 1)[0]
    r = d - sF * g
    a0 = auc(y, pl)
    sg, sr = slope(g, pl), slope(r, pl + g)
    print(f"{lab:<22} {(auc(y, ph)-a0)*1e6:4.0f}  {r2:.2f}  {sF:.2f}  {np.corrcoef(g, d)[0,1]:.2f} | {(auc(y, pl+g)-a0)*1e6:5.0f}  {sg[0]:.2f}±{sg[1]:.2f} | "
          f"{sr[0]:+.2f}±{sr[1]:.2f}  {r.std()/d.std():.2f}", flush=True)
