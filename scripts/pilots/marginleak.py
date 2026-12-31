"""T041 test 4: OOF-margin leak. D = booster - its GLM start (raw logits). For cells (feature value v, fold k) regress mean D on the label noise of
the SAME fold's rows (own) and of the other folds (oth). Honest: b_own = 0. Margin leak: booster_k corrected margins that had seen fold-k labels -> b_own < 0."""
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "scripts/pilots")
from attrition import data  # noqa: E402
from gramlib import *  # noqa: E402,F403

ds = data.load(with_original=False).train.set_index("id").loc[Y["id"]]
c = np.load("artifacts/logs/cands1231.npz")
q = 1 / (1 + np.exp(-c["B20-am_C0.003|o"]))
e = y - q
fi = f.astype(np.int64)
cells = []
for col in ds.columns:
    if col == "attrition":
        continue
    v = ds[col].astype("category").cat.codes.to_numpy().astype(np.int64)
    if v.max() < 20:
        continue
    nv = int(v.max()) + 1
    cell = v * 5 + fi
    n = np.bincount(cell, minlength=nv * 5)
    es = np.bincount(cell, e, nv * 5)
    tot, nt = np.repeat(np.bincount(v, e, nv), 5), np.repeat(np.bincount(v, minlength=nv), 5)
    ok = (n > 0) & (nt - n > 0)
    cells.append((cell, nv * 5, n, ok, es[ok] / n[ok], (tot - es)[ok] / (nt - n)[ok]))


def leak(D):
    D = D - D.mean()
    A, B, S2, N = np.zeros((2, 2)), np.zeros(2), 0.0, 0
    for cell, L, n, ok, own, oth in cells:
        m = np.bincount(cell, D, L)[ok] / n[ok]
        U, w = np.c_[own, oth], n[ok]
        A += (U * w[:, None]).T @ U
        B += (U * w[:, None]).T @ m
        S2 += (w * m**2).sum()
        N += ok.sum()
    b = np.linalg.solve(A, B)
    return b, b / np.sqrt((S2 - b @ B) / N * np.diag(np.linalg.inv(A)))


col = {n: j for j, n in enumerate(names)}
R = np.asarray(X)
if __name__ == "__main__":
    pairs = [("Xsb_amanatar_xgb_v7", "Xsb_amanatar_glm_v4"), ("Xsb_amanatar_xgb_d3_v8", "Xsb_amanatar_glm_ga2m_v8"),
             ("Xsb_amanatar_xgb_d3_v8", "Xsb_amanatar_glm1d_v8"), ("Xsb_amanatar_lgb_v4", "Xsb_amanatar_glm_v4"),
             ("Xsb_amanatar_xgb_v3", "Xsb_amanatar_glm_v4"), ("Xsb_qiuqiuh_lgb_glm_boost_d3", "Xsb_qiuqiuh_gam_1d_poly2"),
             ("Xzt_our10_k4_xgb_gam_boost_d2", "Xsb_superduperspacezebra_giraffe_clean_glm94"),
             ("NEW_383_tabm", "Xsb_superduperspacezebra_giraffe_clean_glm94"), ("Xdim_m005_glm_init_lgbm", "Xdim_m004_token_pair_glm"),
             ("E0008", "E0012"), ("E0014", "E0012")]
    for a, b0 in pairs:
        if a not in col or b0 not in col:
            print("missing", a if a not in col else b0)
            continue
        b, t = leak(R[:, col[a]].astype(np.float64) - R[:, col[b0]])
        print(f"{a} - {b0}: b_own {b[0]:+.4f} (t {t[0]:+.1f})  b_oth {b[1]:+.4f} (t {t[1]:+.1f})", flush=True)
    for k in ("B18_C0.1", "B20_C0.1", "B0018", "B0015", "B20-am_C0.003", "B0003"):
        b, t = leak(c[k + "|o"] - c["B0002|o"])
        print(f"stack {k}-B0002: b_own {b[0]:+.4f} (t {t[0]:+.1f}) b_oth {b[1]:+.4f} (t {t[1]:+.1f})", flush=True)
