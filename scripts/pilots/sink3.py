"""Probe: B0018 + ALL eligible members of the other Dec-26 banks (no per-member selection). Eligible = loads with test preds,
no stack/blend/meta words (plus giraffe pure_nonneg/nested/moe), bank not fold-mismatched (goodpjw2008), |r| < 0.9995 vs every
B0018 member and earlier candidates, and s42-aligned by the T037 lineage detector (F_s42/F_s7 >= 20)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("BASE", "B0018")
sys.path.insert(0, "scripts/pilots")
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import scout_banks as sb  # noqa: E402  (module-level: loads data + BASE)
from attrition import cv, ensemble, evaluate  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
BANKS = ["georgymamarin", "superduperspacezebra", "dimitriostsiakoulias", "subodhdahal", "noir1112", "next2060",
         "dhananjayk2609", "sarath02003", "adrianmcmahon", "manmandeai"]
BAD = ("stack", "blend", "meta", "submission", "ensemble", "pure_nonneg", "pure_nested", "pure_moe")
runs = sb._reg[sb.BASE]["runs"]
oof, _ = ensemble.load(runs)
y, f = oof["attrition"].to_numpy(), oof["fold"].to_numpy()
f7 = cv.load_folds("skf_k5_s7", oof["id"])
Z = ensemble._logit(oof[runs].to_numpy()); del oof
base = sb.zb
Zs = (Z - Z.mean(0)) / Z.std(0)


def F(r, ff):
    r = r - r.mean(); mm = np.array([r[ff == k].mean() for k in range(5)]); n = np.bincount(ff)
    return float((n * mm**2).sum() / 4 / r.var())


keep, cols, log = [], [], []
for bank in BANKS:
    for name, (po, pt) in sb.members(Path("data/external/banks/sweep1226") / bank).items():
        if pt is None or any(t in name.lower() for t in BAD):
            continue
        z = ensemble._logit(np.clip(po, 1e-7, 1 - 1e-7))
        zs = (z - z.mean()) / z.std()
        r = np.abs(Zs.T @ zs / len(zs)).max()
        if cols:
            r = max(r, np.abs(np.column_stack(cols).T @ zs / len(zs)).max())
        ratio = F(z - base, f) / max(F(z - base, f7), 1e-9)
        ok = r < 0.9995 and ratio >= 20
        log.append(f"{bank}/{name} r={r:.5f} lineage={ratio:.1f} {'KEEP' if ok else ''}")
        if ok:
            keep.append(f"{bank}/{name}"); cols.append(zs)
Path("artifacts/logs/sink3_members.txt").write_text("\n".join(keep))
Path("artifacts/logs/sink3_screen.txt").write_text("\n".join(log))
print(f"kept {len(keep)} of {len(log)}", flush=True)
del Zs
X = np.hstack([Z, np.column_stack(cols)])


def nested(X, C):
    p = np.zeros(len(y))
    for k in range(5):
        tr = f != k
        p[~tr] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[~tr])
    return p, np.array([evaluate.auc(y[f == k], p[f == k]) for k in range(5)])


b, bf = nested(Z, 0.003)
p, pf = nested(X, 0.003)
d = pf - bf
print(f"{sb.BASE} {evaluate.auc(y, b):.7f} -> +{len(keep)}: {evaluate.auc(y, p):.7f} d={evaluate.auc(y, p) - evaluate.auc(y, b):+.2e} "
      f"folds>0 {(d > 0).sum()}/5 {np.round(d * 1e5, 1)}e-5", flush=True)
