"""T041: label-free estimate of TEST gain. For honest members E[y*m] is equal on OOF and test (fold noise is independent of y given x),
so test loglik(m) = E_oof[y*m] - E_test[log(1+e^m)]. Differences d use covariances (intercept-free); AUC scale kappa calibrated on OOF."""
import sys

import numpy as np

sys.path.insert(0, "scripts/pilots")
from gramlib import *  # noqa: E402,F403


def gain(p1, p0, t1, t0):
    """(oof, test, se) loglik gain per row x1e6 of score 1 over 0 with each optimally centred."""
    def terms(m1, m0):
        d = m1 - m0
        qb = (np.logaddexp(0, m1) - np.logaddexp(0, m0)) / np.where(np.abs(d) < 1e-9, 1, d)
        return d, np.where(np.abs(d) < 1e-9, 1 / (1 + np.exp(-m0)), qb)
    d, qb = terms(p1, p0)
    dt, qt = terms(t1, t0)
    a = (y - y.mean()) * (d - d.mean())
    b = (qb - qb.mean()) * (d - d.mean())
    c = (qt - qt.mean()) * (dt - dt.mean())
    return a.mean() - b.mean(), a.mean() - c.mean(), np.sqrt(b.var() / len(b) + c.var() / len(c))


if __name__ == "__main__":
    def lg(q):
        return np.log(q / (1 - q))
    rec = {}
    for r in ["B0001", "B0002", "B0003", "B0004", "B0007", "B0015", "B0017", "B0018"]:
        rec[r] = (lg(pd.read_parquet(f"artifacts/oof/{r}.parquet").set_index("id").loc[Y["id"]].pred.to_numpy()),
                  lg(pd.read_parquet(f"artifacts/test/{r}.parquet").set_index("id").loc[Y["tid"]].pred.to_numpy()))
    N20 = np.arange(n18 + 2)
    reg = {json.loads(x)["run_id"]: json.loads(x) for x in open("experiments/registry.jsonl", encoding="utf-8")}
    b3 = np.array([names.index(m) for m in reg["B0003"]["runs"] if m in names])
    print("B0003 members found", len(b3), "of", len(reg["B0003"]["runs"]))
    for C in (0.003, 0.03, 0.3):
        rec[f"B3set C{C}"] = (nested(b3, C), test(b3, C))
    noam = B18[np.array([publisher(names[i]) != "amanatar" for i in B18])]
    for lab, ix in (("B18", B18), ("B20", N20), ("B20-am", np.r_[noam, n18, n18 + 1])):
        for C in (0.003, 0.01, 0.03, 0.1, 1.0):
            rec[f"{lab} C{C}"] = (nested(ix, C), test(ix, C))
    p0, t0 = rec["B0003"]
    a0 = auc(y, p0)
    pub = {"B0001": .83824, "B0002": .83870, "B0004": .83884, "B0007": .83884, "B0015": .83893, "B0018": .83889}
    res = {k: gain(p, p0, t, t0) for k, (p, t) in rec.items() if k != "B0003"}
    K = {k: (auc(y, rec[k][0]) - a0) / res[k][0] for k in res}
    kap = np.median([K[k] for k in res if k.startswith("B2") or k.startswith("B18")])
    print("kappa", round(kap, 3))
    print(f"{'vs B0003':<14} dCV    | est dTEST ± se | public")
    for k in res:
        o, te, se = res[k]
        print(f"{k:<14} {(auc(y, rec[k][0])-a0)*1e6:+5.0f} | {te*K[k]*1e6:+5.0f} ± {se*abs(K[k])*1e6:3.0f}    | {'' if k not in pub else round((pub[k]-.83888)*1e6)}", flush=True)
    np.savez("artifacts/logs/cands1231.npz", **{k.replace(" ", "_") + s: v[i] for k, v in rec.items() for i, s in enumerate(["|o", "|t"])})
