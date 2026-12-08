"""Install the pre-commit hook (hygiene check). Idempotent. Worktrees share the hook via the common git dir.

    uv run python scripts/install_git_hooks.py
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = """#!/bin/sh
# installed by scripts/install_git_hooks.py
root="$(git rev-parse --show-toplevel)"
if command -v uv >/dev/null 2>&1; then
  uv run --no-sync --project "$root" python "$root/scripts/check_hygiene.py" --staged
else
  python "$root/scripts/check_hygiene.py" --staged
fi
"""

common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True,
                        check=True).stdout.strip()
hooks = (ROOT / common).resolve() / "hooks"
hooks.mkdir(exist_ok=True)
(hooks / "pre-commit").write_text(HOOK, encoding="utf-8", newline="\n")
print(f"installed {hooks / 'pre-commit'}")
