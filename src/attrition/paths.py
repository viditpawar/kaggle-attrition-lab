"""Filesystem layout. Data/artifact roots can be overridden so a Codex worktree can share the main checkout's data."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DOCS = ROOT / "docs"
SUBMISSIONS = ROOT / "submissions"


def manifest_path() -> Path:
    return Path(os.environ.get("ATTRITION_MANIFEST", CONFIGS / "data_manifest.json"))


def experiments_dir() -> Path:
    """Overridable so tests never touch the real results.csv / registry.jsonl."""
    return Path(os.environ.get("ATTRITION_EXPERIMENTS_ROOT", ROOT / "experiments"))


def results_csv() -> Path:
    return experiments_dir() / "results.csv"


def registry_jsonl() -> Path:
    return experiments_dir() / "registry.jsonl"


def data_root() -> Path:
    return Path(os.environ.get("ATTRITION_DATA_ROOT", ROOT / "data"))


def artifacts_root() -> Path:
    return Path(os.environ.get("ATTRITION_ARTIFACTS_ROOT", ROOT / "artifacts"))


def raw(name: str) -> Path:
    return data_root() / "raw" / name


def original_csv() -> Path:
    return data_root() / "external" / "original" / "employee_attrition_hr_2026.csv"


def processed() -> Path:
    p = data_root() / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def folds_path(name: str) -> Path:
    return processed() / "folds" / f"{name}.parquet"


def artifact_dir(kind: str) -> Path:
    p = artifacts_root() / kind
    p.mkdir(parents=True, exist_ok=True)
    return p
