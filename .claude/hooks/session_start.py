"""SessionStart hook: inject the minimum context to resume work (HANDOFF + PROJECT_STATE), capped for token economy."""

import os
import sys
from pathlib import Path

root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
MAX_LINES = 70


def head(path: Path, n: int) -> str:
    if not path.exists():
        return f"({path.name} missing)"
    lines = path.read_text(encoding="utf-8").splitlines()
    more = f"\n... ({len(lines) - n} more lines in {path.relative_to(root)})" if len(lines) > n else ""
    return "\n".join(lines[:n]) + more


sys.stdout.reconfigure(encoding="utf-8")
print("=== docs/HANDOFF.md ===")
print(head(root / "docs" / "HANDOFF.md", MAX_LINES))
print("\n=== docs/PROJECT_STATE.md ===")
print(head(root / "docs" / "PROJECT_STATE.md", MAX_LINES))
