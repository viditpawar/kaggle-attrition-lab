"""Experiment bookkeeping: results.csv (comparison table) + registry.jsonl (full metadata).

Both files are append-only and written ONLY through this module, never by hand.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata

from attrition import paths

RESULT_COLUMNS = [
    "run_id", "date_utc", "agent", "parent", "model", "features", "original", "folds", "seed",
    "cv_auc", "fold_mean", "fold_std", "fold_aucs", "public_lb", "status", "note",
]
STATUSES = {"new", "baseline", "accepted", "rejected", "inconclusive", "noise", "superseded", "benchmark", "confirmation"}


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"git_sha": run("rev-parse", "--short", "HEAD"), "git_dirty": bool(run("status", "--porcelain", "--", "src", "configs"))}


def versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[pkg] = metadata.version(pkg)
    return out


def read_results() -> list[dict]:
    p = paths.results_csv()
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_exists(run_id: str) -> bool:
    return any(r["run_id"] == run_id for r in read_results())


def append_result(row: dict) -> None:
    p = paths.results_csv()
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})


def append_registry(record: dict) -> None:
    p = paths.registry_jsonl()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def update_result(run_id: str, **fields) -> None:
    """Edit status / public_lb / note of an existing row (the only sanctioned in-place edit)."""
    allowed = {"status", "public_lb", "note"}
    if set(fields) - allowed:
        raise ValueError(f"only {allowed} may be edited")
    if "status" in fields and fields["status"] not in STATUSES:
        raise ValueError(f"status must be one of {sorted(STATUSES)}")
    rows = read_results()
    hit = [r for r in rows if r["run_id"] == run_id]
    if not hit:
        raise KeyError(run_id)
    for r in hit:
        r.update({k: str(v) for k, v in fields.items()})
    with paths.results_csv().open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
