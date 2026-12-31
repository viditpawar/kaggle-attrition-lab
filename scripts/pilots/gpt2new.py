import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from clean2 import *  # noqa: E402,F403

g = pd.read_csv("data/external/banks/sweep1231/next2060/gpt2_own_oof.csv")
gt = pd.read_csv("data/external/banks/sweep1231/next2060/gpt2_own_test.csv")
print(g.columns.tolist(), len(g), gt.columns.tolist(), len(gt)); print(g.head(2).to_string())
f_ = np.load("data/external/banks/sweep1231/angj/field_orders.npz", allow_pickle=False)
for k in f_.files:
    a = f_[k]
    print(k, a.shape, a.dtype, a.ravel()[:4])
full = np.r_[clean, n383]
base = nested(full, .003)
q = 1 / (1 + np.exp(-base))
for fo in (0, 1):
    vi = f_[f"valid_idx_{fo}"]
    print("fold idx match", fo, (f[vi] == fo).all() if len(vi) else None, np.bincount(f[vi], minlength=5))
from sklearn.linear_model import LogisticRegression  # noqa: E402

own = g.set_index("id").loc[Y["id"]].gpt2_llr.to_numpy()
ownt = gt.set_index("id").loc[Y["tid"]].gpt2_llr.to_numpy()
assert (g.set_index("id").loc[Y["id"]].fold.to_numpy() == f).all()
print("gpt2_own auc", round(auc(y, own), 6), "corr vedant", round(np.corrcoef(own, X[:, i["Xvd_gpt2_llr"]])[0, 1], 5))
bt = test(full, .003)


def add(cols, colst, b, btst, fl):
    """cross-fitted add-on weights over folds fl, offset via free slope."""
    m = np.isin(f, fl)
    out = np.full(len(y), np.nan)
    Z = np.c_[b, cols]
    for k in fl:
        tr = m & (f != k)
        lr = LogisticRegression(C=1e3, max_iter=500).fit(Z[tr], y[tr])
        out[f == k] = lr.decision_function(Z[f == k])
    lr = LogisticRegression(C=1e3, max_iter=500).fit(Z[m], y[m])
    return out, lr.decision_function(np.c_[btst, colst]), lr.coef_[0]


o, t, w = add(own[:, None], ownt[:, None], base, bt, [0, 1, 2, 3, 4])
print("gpt2_own add:", np.round((folds_auc(o) - folds_auc(base)) * 1e6), "w", w.round(3))
A, B = np.full(len(y), np.nan), np.full(len(y), np.nan)
for fo in (0, 1):
    A[f_[f"valid_idx_{fo}"]], B[f_[f"valid_idx_{fo}"]] = f_[f"A_valid_{fo}"], f_[f"B_valid_{fo}"]
At, Bt = (f_["A_test_0"] + f_["A_test_1"]) / 2, (f_["B_test_0"] + f_["B_test_1"]) / 2
for k in (0, 1):
    r = rows[k]
    print("fold", k, "A", round(auc(y[r], A[r]), 5), "B", round(auc(y[r], B[r]), 5), "vedant", round(auc(y[r], X[r, i["Xvd_gpt2_llr"]]), 5), "own", round(auc(y[r], own[r]), 5), "base", round(auc(y[r], base[r]), 5))
for lab, c, ct in (("A", A[:, None], At[:, None]), ("B", B[:, None], Bt[:, None]), ("A+B", np.c_[A, B], np.c_[At, Bt]), ("A+B+own", np.c_[A, B, own], np.c_[At, Bt, ownt]),
                   ("mean(A,B)", ((A + B) / 2)[:, None], ((At + Bt) / 2)[:, None]), ("mean(A,B,own)", ((A + B + own) / 3)[:, None], ((At + Bt + ownt) / 3)[:, None])):
    o, t, w = add(np.nan_to_num(c), ct, base, bt, [0, 1])
    print(f"{lab:<14} fold0 {(auc(y[rows[0]], o[rows[0]])-auc(y[rows[0]], base[rows[0]]))*1e6:+5.0f} fold1 {(auc(y[rows[1]], o[rows[1]])-auc(y[rows[1]], base[rows[1]]))*1e6:+5.0f} w {w.round(3)}", flush=True)
np.savez("artifacts/logs/gpt2new.npz", own=own, ownt=ownt, A=A, B=B, At=At, Bt=Bt)
