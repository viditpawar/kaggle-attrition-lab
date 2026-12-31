import sys

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from clean2 import *  # noqa: E402,F403

for a in ("S3_next2060/base_oof:gentf_fixed_bag4", "NEW_383_tabm", "NEW_halnet_g"):
    z = np.asarray(X[:, i[a]])
    r = np.array([np.corrcoef(z[::7], X[::7, j])[0, 1] for j in clean])
    o = np.argsort(-r)[:4]
    print(a, round(auc(y, z), 6), [(names[clean[j]], round(r[j], 5)) for j in o])
top = sorted(((auc(y, X[:, j]), names[j]) for j in clean), reverse=True)[:8]
print("best clean singles", [(round(a, 6), n) for a, n in top])
w = solve(np.r_[clean, n383], 0.003, [0, 1, 2, 3, 4])
print("383 weights", w[n383], "vedant", w[i["Xvd_gpt2_llr"]])
for nm_, drop in (("resmlp only", [n383[0]]), ("tabm only", [n383[1]])):
    print(nm_, round((auc(y, nested(np.r_[clean, drop], .003)) - auc(y, nested(clean, .003))) * 1e6))
# copy test with stronger copier: raw features + clean stack score, several groups
ds = data.load(with_original=False)
tr, te = ds.train.set_index("id").loc[Y["id"]], ds.test.set_index("id").loc[Y["tid"]]
feats = [c for c in te.columns if c != "attrition"]
Xa, Xb = [], []
for c in feats:
    if pd.api.types.is_numeric_dtype(tr[c]):
        Xa.append(tr[c].to_numpy(np.float32)); Xb.append(te[c].to_numpy(np.float32))
    else:
        lv = pd.Index(sorted(te[c].astype(str).unique()))
        Xa.append(lv.get_indexer(tr[c].astype(str)).astype(np.float32)); Xb.append(lv.get_indexer(te[c].astype(str)).astype(np.float32))
full = np.r_[clean, n383]
noved = np.array([j for j in clean if names[j] != "Xvd_gpt2_llr"])
amx = np.array([j for j in range(P) if am[j]])
fmx = np.array([j for j in B18 if fm[j]])
G_ = {"383 (2)": (full, clean), "vedant gpt2 (1)": (clean, noved), "amanatar (31)": (np.r_[clean, amx], clean), "fold-mixed (46)": (np.r_[clean, fmx], clean),
      "qiuqiuh (26)": (clean, clean[pub[clean] != "qiuqiuh"]), "georgym (51)": (clean, clean[pub[clean] != "georgymamarin"]), "dimitrios": (clean, clean[pub[clean] != "dimitriostsiakoulias"]),
      "next2060": (np.r_[clean, nx], np.r_[clean[pub[clean] != "next2060"]])}
print(f"{'group':<18} CV gain  copy gain  leftover z  slope   sdR  d-weight")
for g, (hi, lo) in G_.items():
    po, ph, pt, th = nested(lo, .003), nested(hi, .003), test(lo, .003), test(hi, .003)
    d, dt = ph - po, th - pt
    m = lgb.train({"objective": "l2", "num_leaves": 63, "learning_rate": .1, "min_data_in_leaf": 100, "feature_fraction": .7, "verbose": -1, "num_threads": 12},
                  lgb.Dataset(np.column_stack(Xb + [pt]), dt / dt.std()), 200)
    c_ = m.predict(np.column_stack(Xa + [po])) * dt.std()
    q = 1 / (1 + np.exp(-po)); B_ = np.c_[np.ones(len(y)), po]
    e = d - c_; e = e - B_ @ np.linalg.lstsq(B_, e, rcond=None)[0]
    v = (e**2 * q * (1 - q)).sum(); num = (e * (y - q)).sum()
    a0 = auc(y, po)
    print(f"{g:<18} {(auc(y, ph)-a0)*1e6:+5.0f}   {(auc(y, po+c_)-a0)*1e6:+5.0f}   {num/np.sqrt(v):5.1f}   {num/v:5.2f}   {d.std()/dt.std():.2f}", flush=True)
