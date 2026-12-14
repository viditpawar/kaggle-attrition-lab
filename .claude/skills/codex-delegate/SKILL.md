---
name: codex-delegate
description: Delegate a review, challenge, or isolated implementation task to Codex CLI safely (sandboxed, worktree-isolated) and integrate the result.
---

Use only when it saves real effort: second opinions at phase gates, isolated modules with tests, stubborn bugs. Budget ~1–3 per phase.

**Brief** (keep short; reference files, don't paste them):
```
Task T###: <goal>. Context: read AGENTS.md, docs/PROJECT_STATE.md, then <specific files>.
Constraints: <claimed files only>; no network; don't edit docs/*, experiments/*.
Deliverable: <code+tests | review>. Final message: summary, files changed, commands run with exact outputs,
open risks, proposed doc text (if any). Disagree with the plan when you have a testable reason.
```

**Review / challenge (read-only):**
`codex exec -s read-only --ephemeral -C "$PWD" -o docs/reviews/$(date +%F)-codex-<topic>.md "<brief>" < /dev/null`

**Always close stdin (`< /dev/null`)** when running in the background: otherwise `codex exec` waits forever on "Reading additional input from stdin" (T031 hung 3 h, 2026-12-08).

**Diff review:** `codex exec review` from the branch's worktree.

**Implementation (isolated):**
1. Add a ROADMAP Active row (owner codex, claimed files). `git worktree add ../kaggle-attrition-lab-codex/wt -b codex/T###-<slug>`
2. `ATTRITION_DATA_ROOT="$PWD/data" ATTRITION_ARTIFACTS_ROOT="$PWD/artifacts/codex" codex exec -s workspace-write --ephemeral -C ../kaggle-attrition-lab-codex/wt -o artifacts/logs/codex-T###.md "<brief>" < /dev/null`
   (run in background; keep working on unclaimed files).
3. Validate: read the diff yourself; run `uv run pytest` + `ruff` in the worktree; use the `leakage-auditor` subagent for feature/CV code.
   Re-run any metric Codex reports on the main worktree before recording it.
4. Merge with `git merge --no-ff codex/T###-<slug>`, then `git worktree remove ../kaggle-attrition-lab-codex/wt` and `git branch -d codex/T###-<slug>`.
5. Triage the recommendations in `docs/reviews/` (review-triage skill). Never use `--dangerously-bypass-approvals-and-sandbox`.

**Known constraints (learned T011, 2026-12-07):** in `workspace-write` on Windows, Codex cannot commit in a linked worktree
(git metadata lives in the main repo's `.git`, outside its writable root) and cannot execute `uv.exe`. It runs `.venv\Scripts\python`
directly. Expect uncommitted changes; the lead reviews, commits on the branch, verifies with **the main env** (`uv run pytest` from the
main checkout after merge, or a Windows-style `UV_PROJECT_ENVIRONMENT=D:/...`), then merges. Never chain `pytest | tail && git merge`:
the pipe hides the failure exit code.

**Learned 2026-12-08:** files that Codex's sandbox creates belong to the sandbox account; the lead cannot delete them without admin
rights. Briefs must tell Codex to run pytest with `-p no:cacheprovider --basetemp .tmp-pytest` (inside its worktree) and to run only
targeted tests; the lead runs the full suite after merge. Leftover sandbox-owned folders need, in an elevated shell (user action):
`takeown /f <dir> /r /d y` then `icacls <dir> /grant %USERNAME%:F /t`, then delete.

**Learned 2026-12-14:** always use the ONE permanent folder `../kaggle-attrition-lab-codex/wt` for Codex worktrees (never a new
sibling folder per task): sandbox-owned leftovers then stay inside one folder, and the user sees only two folders. Never ask the user to
delete a worktree folder while a Codex task runs in it (T034's first run was lost that way).
