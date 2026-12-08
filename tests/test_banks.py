"""banks.py refuses anything that is not an exact, fold-identical, verifiable bank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _bank(sandbox, mutate=None):
    from attrition import banks, data, evaluate
    from attrition.cv import load_folds

    ds = data.load(with_original=False)
    y = ds.train["attrition"].to_numpy()
    fold = np.asarray(load_folds("skf_k5_s42", ds.train["id"]))
    rng = np.random.default_rng(1)
    p = np.clip(0.3 * y + 0.7 * rng.random(len(y)), 0, 1)
    oof = pd.DataFrame({"id": ds.train["id"], "fold": (fold + 2) % 5, "attrition": y, "m1": p})  # relabelled folds
    test = pd.DataFrame({"id": ds.test["id"], "m1": rng.random(len(ds.test))})
    members = pd.DataFrame({"model_id": ["m1"], "cv_auc": [evaluate.auc(y, p)]})
    if mutate:
        oof, test, members = mutate(oof, test, members)
    d = sandbox / "data" / "external" / "banks" / "t"
    d.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(d / "oof.parquet", index=False)
    test.to_parquet(d / "test.parquet", index=False)
    members.to_csv(d / "members.csv", index=False)
    spec = {"ref": "test/t", "license": "CC0-1.0", "dir": "external/banks/t", "oof": "oof.parquet",
            "test": "test.parquet", "members": "members.csv", "tag": "t", "scale": "prob"}
    return banks.import_bank("t", spec)


def test_bank_import_ok(sandbox):
    out = _bank(sandbox)
    assert list(out["run"]) == ["Xt_m1"]
    assert (sandbox / "artifacts" / "oof" / "Xt_m1.parquet").exists()


@pytest.mark.parametrize("mutate, msg", [
    (lambda o, t, m: (o.assign(fold=np.arange(len(o)) % 5), t, m), "fold partition"),
    (lambda o, t, m: (pd.concat([o, o.head(1)]), t, m), "duplicate ids"),
    (lambda o, t, m: (o.iloc[1:], t, m), "not exactly"),
    (lambda o, t, m: (o, t.iloc[1:], m), "not exactly"),
    (lambda o, t, m: (o.assign(m1=o["m1"] * 2), t, m.assign(cv_auc=np.nan)), "outside"),
    (lambda o, t, m: (o, t.assign(m1=np.nan), m), "non-finite"),
    (lambda o, t, m: (o, t, m.assign(cv_auc=m["cv_auc"] + 1e-3)), "differs from reported"),
])
def test_bank_import_refusals(sandbox, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        _bank(sandbox, mutate)


def test_bank_checksum_pin(sandbox):
    from attrition import banks

    _bank(sandbox)
    spec = {"dir": "external/banks/t", "sha256": {"oof.parquet": "0" * 64}}
    with pytest.raises(ValueError, match="checksum"):
        banks.import_bank("t", spec)


def test_bijective():
    from attrition.banks import bijective

    a = np.array([0, 0, 1, 1, 2])
    assert bijective(a, (a + 1) % 3)
    assert not bijective(a, np.array([0, 0, 1, 1, 1]))  # merged blocks
    assert not bijective(a, np.array([0, 1, 1, 1, 2]))  # split block


def test_registered_bank_requires_pins(sandbox, monkeypatch):
    import json

    from attrition import banks

    _bank(sandbox)  # writes files for bank "t"
    spec = {"ref": "test/t", "license": "CC0-1.0", "dir": "external/banks/t", "oof": "oof.parquet",
            "test": "test.parquet", "members": "members.csv", "tag": "t", "scale": "prob"}
    monkeypatch.setitem(banks.BANKS, "t", spec)
    pins = sandbox / "pins.json"
    monkeypatch.setattr(banks, "PINS", pins)
    with pytest.raises(ValueError, match="no pinned checksums"):
        banks.import_bank("t")
    d = sandbox / "data" / "external" / "banks" / "t"
    pins.write_text(json.dumps({"t": {"files": {"oof.parquet": banks._sha256(d / "oof.parquet")}}}))
    with pytest.raises(ValueError, match="test.parquet is not pinned"):
        banks.import_bank("t")
    full = {f: banks._sha256(d / f) for f in ("oof.parquet", "test.parquet", "members.csv")}
    pins.write_text(json.dumps({"t": {"files": full}}))
    assert list(banks.import_bank("t")["run"]) == ["Xt_m1"]
