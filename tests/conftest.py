"""Synthetic mini-dataset in an isolated tmp tree: tests never touch real data, results.csv or the manifest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _frame(n: int, rng: np.random.Generator, with_target: bool, id0: int = 0) -> pd.DataFrame:
    df = pd.DataFrame({
        "id": np.arange(id0, id0 + n),
        "age": rng.integers(20, 60, n),
        "burnout_score": rng.normal(5, 2, n).round(1),
        "department": rng.choice(["Sales", "Engineering", "HR"], n),
        "work_mode": rng.choice(["Onsite", "Hybrid", "Remote"], n),
    })
    if with_target:
        logit = -1.5 + 0.5 * (df["burnout_score"] - 5) + 0.6 * (df["work_mode"] == "Onsite")
        df["attrition"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "raw").mkdir(parents=True)
    (root / "external" / "original").mkdir(parents=True)
    train = _frame(3000, rng, True)
    test = _frame(1000, rng, False, id0=3000)
    orig = _frame(300, rng, True).drop(columns="id").assign(employee_id=np.arange(300))
    train.to_csv(root / "raw" / "train.csv", index=False)
    test.to_csv(root / "raw" / "test.csv", index=False)
    pd.DataFrame({"id": test["id"], "attrition": 0.5}).to_csv(root / "raw" / "sample_submission.csv", index=False)
    orig.to_csv(root / "external" / "original" / "employee_attrition_hr_2026.csv", index=False)
    monkeypatch.setenv("ATTRITION_DATA_ROOT", str(root))
    monkeypatch.setenv("ATTRITION_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("ATTRITION_EXPERIMENTS_ROOT", str(tmp_path / "experiments"))
    monkeypatch.setenv("ATTRITION_MANIFEST", str(tmp_path / "data_manifest.json"))
    from attrition import cv, manifest

    manifest.build()
    cv.create(5, 42)
    return tmp_path
