"""Dataset provenance: SHA-256, shape and schema fingerprint for every input file.

    uv run python -m attrition.manifest build    # (re)record current files
    uv run python -m attrition.manifest verify   # fail if any file changed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from attrition import paths

FILES = {
    "train": "raw/train.csv",
    "test": "raw/test.csv",
    "sample_submission": "raw/sample_submission.csv",
    "original": "external/original/employee_attrition_hr_2026.csv",
}
SOURCES = {
    "train": "kaggle competition playground-series-s6e12 (competition rules; CC BY 4.0 data)",
    "test": "kaggle competition playground-series-s6e12",
    "sample_submission": "kaggle competition playground-series-s6e12",
    "original": "kaggle dataset uditjain13/employee-attrition-and-hr-analytics-2026 (CC0-1.0, NumPy-synthetic)",
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def schema_fingerprint(df: pd.DataFrame) -> str:
    sig = "|".join(f"{c}:{t}" for c, t in df.dtypes.astype(str).items())
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


def describe(path: Path) -> dict:
    df = pd.read_csv(path)
    return {
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "schema_fingerprint": schema_fingerprint(df),
        "columns": list(df.columns),
    }


def build() -> dict:
    root = paths.data_root()
    out = {}
    for key, rel in FILES.items():
        p = root / rel
        if p.exists():
            out[key] = {"path": rel, "source": SOURCES[key], **describe(p)}
        else:
            print(f"[manifest] missing, skipped: {rel}")
    paths.manifest_path().write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def verify(keys: list[str] | None = None) -> list[str]:
    """Return a list of problems (empty == OK). Checks hash only (fast enough: ~150 MB)."""
    if not paths.manifest_path().exists():
        return ["configs/data_manifest.json missing - run `python -m attrition.manifest build`"]
    manifest = json.loads(paths.manifest_path().read_text(encoding="utf-8"))
    problems = []
    for key in keys or list(manifest):
        entry = manifest.get(key)
        if entry is None:
            problems.append(f"{key}: not in manifest")
            continue
        p = paths.data_root() / entry["path"]
        if not p.exists():
            problems.append(f"{key}: file missing at {p}")
        elif sha256(p) != entry["sha256"]:
            problems.append(f"{key}: sha256 mismatch ({p})")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "verify"])
    args = ap.parse_args()
    if args.cmd == "build":
        for k, v in build().items():
            print(f"{k:18s} rows={v['rows']:>7} cols={v['cols']:>3} schema={v['schema_fingerprint']} sha={v['sha256'][:12]}")
    else:
        problems = verify()
        print("manifest OK" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
