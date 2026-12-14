"""T024 scout: load candidate public banks (unpinned, read-only), align to competition ids, screen each member.
Screen = AUC, max rank corr to current B0003 members, and a cheap nested 2-input add-one: per outer fold k, LR on
[logit(B0003 OOF), logit(member)] fitted on folds != k, scored on fold k. Only screened winners get a formal pinned import."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import data, ensemble, evaluate

ds = data.load(with_original=False)
ids, y = ds.train["id"].to_numpy(), ds.train["attrition"].to_numpy()
tid = ds.test["id"].to_numpy()
base, _ = ensemble.load(["B0003"])
assert (base["id"].to_numpy() == ids).all()
folds, zb = base["fold"].to_numpy(), ensemble._logit(base["B0003"].to_numpy())
kept = open("artifacts/logs/bank_kept.txt").read().split()
mem, _ = ensemble.load(kept)
R = np.column_stack([mem[k].rank().to_numpy() for k in kept]).astype(np.float32)
R = (R - R.mean(0)) / R.std(0)
base_auc = evaluate.auc(y, base["B0003"].to_numpy())


def as_prob(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return 1 / (1 + np.exp(-v)) if (v.min() < 0 or v.max() > 1) else v


def members(d: Path):
    out = {}
    for f in sorted(d.glob("*.npy")):
        if f.stem.endswith("_oof") and (d / (f.stem[:-4] + "_test.npy")).exists():
            a = np.load(f, allow_pickle=False)
            if a.ndim == 1 and len(a) == len(ids):
                out[f.stem[:-4]] = (as_prob(a), as_prob(np.load(d / (f.stem[:-4] + "_test.npy"), allow_pickle=False)))
    if (d / "oof").is_dir() and (d / "test").is_dir():  # super-bank layout: oof/<m>.npy + test/<m>.npy (logits)
        for f in sorted((d / "oof").glob("*.npy")):
            t = d / "test" / f.name
            a = np.load(f, allow_pickle=False)
            if t.exists() and a.ndim == 1 and len(a) == len(ids):
                out[f.stem] = (as_prob(a), as_prob(np.load(t, allow_pickle=False)))
    for f in sorted(list(d.glob("*.parquet")) + list(d.glob("*.csv"))):
        if "oof" not in f.name.lower():
            continue
        o = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        if "id" not in o.columns or len(o) != len(ids):
            continue
        tf = [g for g in d.iterdir() if g.name == f.name.replace("oof", "test")]
        t = (pd.read_parquet(tf[0]) if tf[0].suffix == ".parquet" else pd.read_csv(tf[0])) if tf else None
        o = o.set_index("id").loc[ids]
        for c in o.columns:
            if c.lower() in ("fold", "target", "attrition", "y", "label") or not np.issubdtype(o[c].dtype, np.number):
                continue
            tv = t.set_index("id").loc[tid, c].to_numpy() if t is not None and c in t.columns else None
            out[f"{f.stem}:{c}"] = (as_prob(o[c].to_numpy()), None if tv is None else as_prob(tv))
    return out


OUT = sys.argv[1] if sys.argv[1].startswith("_") else ""
rows = []
for d in map(Path, [x for x in sys.argv[1:] if not x.startswith("_")]):
    for name, (p, t) in members(d).items():
        if not np.isfinite(p).all():
            continue
        r = pd.Series(p).rank().to_numpy(np.float32)
        r = (r - r.mean()) / r.std()
        corr = (R.T @ r) / len(r)
        zc = ensemble._logit(np.clip(p, 1e-7, 1 - 1e-7))
        s = np.zeros(len(y))
        for k in range(5):
            tr = folds != k
            lr = LogisticRegression(C=1.0).fit(np.c_[zb[tr], zc[tr]], y[tr])
            s[~tr] = lr.decision_function(np.c_[zb[~tr], zc[~tr]])
        rows.append({"bank": d.name, "member": name, "auc": evaluate.auc(y, p), "max_corr": float(corr.max()),
                     "closest": kept[int(corr.argmax())], "add2": evaluate.auc(y, s) - base_auc, "has_test": t is not None})
out = pd.DataFrame(rows).sort_values("add2", ascending=False)
out.to_csv(f"artifacts/logs/scout{OUT}.csv", index=False)
print(out.head(25).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
print(json.dumps({"screened": len(out), "base_auc": base_auc}))
