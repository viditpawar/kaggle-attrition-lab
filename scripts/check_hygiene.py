"""Block commits containing data, large files, or secrets. Stdlib only (runs from the git hook).

    python scripts/check_hygiene.py --staged   # pre-commit hook mode
    python scripts/check_hygiene.py            # all tracked files (used by tests)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_DIRS = ("data/", "artifacts/", "submissions/")
DATA_EXT = {".csv", ".parquet", ".feather", ".pkl", ".joblib", ".zip"}
DATA_ALLOWED_DIRS = ("experiments/", "configs/", "tests/fixtures/")
FORBIDDEN_NAMES = {"kaggle.json", "access_token", "auth.json", ".env"}
SECRET_PATTERNS = [
    re.compile(r"gh[opsu]_[A-Za-z0-9]{30,}"),                 # GitHub tokens
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),                    # OpenAI-style keys
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),                # Anthropic keys
    re.compile(r"KGAT_[A-Za-z0-9]{20,}"),                     # Kaggle access tokens
    re.compile(r"\"key\"\s*:\s*\"[0-9a-f]{32}\""),            # legacy kaggle.json
    re.compile(r"(?i)(api[_-]?key|secret|password)\s*[=:]\s*['\"][^'\"\s]{12,}['\"]"),
]
TRANSCRIPT_HINTS = re.compile(r"(?i)(transcript|\.jsonl\.chat|conversation_export)")
SELF = "scripts/check_hygiene.py"


def files(staged: bool) -> list[str]:
    cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"] if staged else ["git", "ls-files"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f]


def check(paths: list[str]) -> list[str]:
    problems = []
    for rel in paths:
        p = ROOT / rel
        name = Path(rel).name
        if rel.startswith(FORBIDDEN_DIRS) and name != ".gitkeep":
            problems.append(f"{rel}: data/artifacts/submissions are never committed")
        if Path(rel).suffix.lower() in DATA_EXT and not rel.startswith(DATA_ALLOWED_DIRS):
            problems.append(f"{rel}: data-like file outside experiments/ or configs/")
        if name in FORBIDDEN_NAMES or name.startswith(".env"):
            problems.append(f"{rel}: credential file")
        if TRANSCRIPT_HINTS.search(rel):
            problems.append(f"{rel}: looks like a conversation transcript")
        if not p.is_file():
            continue
        if p.stat().st_size > MAX_BYTES:
            problems.append(f"{rel}: {p.stat().st_size / 1e6:.1f} MB > 5 MB")
            continue
        if rel == SELF or rel.startswith("tests/"):
            continue  # pattern definitions / deliberate fake secrets in tests
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                problems.append(f"{rel}: matches secret pattern {pat.pattern[:30]}...")
                break
    return problems


def main() -> int:
    problems = check(files(staged="--staged" in sys.argv))
    if problems:
        print("Repo hygiene check FAILED:\n  " + "\n  ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
