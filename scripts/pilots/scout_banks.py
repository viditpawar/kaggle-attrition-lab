"""T024 scout: load candidate public banks (unpinned, read-only), align to competition ids, screen each member.
Screen = AUC, max rank corr to current B0003 members, and a cheap nested 2-input add-one: per outer fold k, LR on
[logit(B0003 OOF), logit(member)] fitted on folds != k, scored on fold k. Only screened winners get a formal pinned import."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition import data, ensemble, evaluate

ds = data.load(with_original=False)
ids, y = ds.train["id"].to_numpy(), ds.train["attrition"].to_numpy()
tid = ds.test["id"].to_numpy()
BASE = os.environ.get("BASE", "B0003")  # base stack the add-one is measured against
base, _ = ensemble.load([BASE])
assert (base["id"].to_numpy() == ids).all()
folds, zb = base["fold"].to_numpy(), ensemble._logit(base[BASE].to_numpy())
_reg = {json.loads(x)["run_id"]: json.loads(x) for x in open("experiments/registry.jsonl", encoding="utf-8")}
kept = _reg[BASE]["runs"]
SB_ONLY = set(open(os.environ["SB_ONLY"]).read().split()) if os.environ.get("SB_ONLY") else None
SKIP = ("stack", "blend", "meta", "submission", "ensemble")  # fitted combinations of others: leakage risk, excluded
mem, _ = ensemble.load(kept)
R = np.column_stack([mem[k].rank().to_numpy() for k in kept]).astype(np.float32)
R = (R - R.mean(0)) / R.std(0)
base_auc = evaluate.auc(y, base[BASE].to_numpy())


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
            if SB_ONLY is not None and f.stem not in SB_ONLY:
                continue
            t = d / "test" / f.name
            a = np.load(f, allow_pickle=False)
            if t.exists() and a.ndim == 1 and len(a) == len(ids):
                out[f.stem] = (as_prob(a), as_prob(np.load(t, allow_pickle=False)))
    for f in sorted(d.glob("oof_*.npy")):  # prefix layout: oof_<m>.npy + test_<m>.npy
        t = d / ("test_" + f.name[4:])
        a = np.load(f, allow_pickle=False)
        if t.exists() and a.ndim == 1 and len(a) == len(ids):
            out[f.stem[4:]] = (as_prob(a), as_prob(np.load(t, allow_pickle=False)))
    po, pt = d / "oof" / "predictions.parquet", d / "test" / "predictions.parquet"
    if po.exists() and pt.exists():  # oof/predictions.parquet + test/predictions.parquet (id + model columns)
        o, t = pd.read_parquet(po), pd.read_parquet(pt)
        o, t = o.set_index("id").loc[ids], t.set_index("id").loc[tid]
        for c in o.columns:
            if np.issubdtype(o[c].dtype, np.number) and c in t.columns and "fold" not in c.lower():
                out[f"pred:{c}"] = (as_prob(o[c].to_numpy()), as_prob(t[c].to_numpy()))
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


def main():
    OUT = sys.argv[1] if sys.argv[1].startswith("_") else ""
    rows = []
    for d in map(Path, [x for x in sys.argv[1:] if not x.startswith("_")]):
        for name, (p, t) in members(d).items():
            if any(k in name.lower() for k in SKIP) or not np.isfinite(p).all():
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


if __name__ == "__main__":
    main()
