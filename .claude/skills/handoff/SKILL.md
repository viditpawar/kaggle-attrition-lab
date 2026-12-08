---
name: handoff
description: Persist session state for the next Claude/Codex session and the external reviewer. Use at session end, after a milestone, or before context compaction.
---

1. `uv run python -m attrition.report --update-state` (regenerates the PROJECT_STATE results block).
2. Edit `docs/PROJECT_STATE.md` hand-written parts: phase, key numbers (only from results.csv/command output), blockers, top-3 priorities.
3. `docs/ROADMAP.md`: move finished tasks to Done with evidence (run ids / commits); update Active (owner + claimed files) and Next.
4. **Overwrite** `docs/HANDOFF.md` (≤ 60 lines): date, lead, worktree states (main clean?, codex branch?), done this session,
   in-flight work (background jobs, Codex tasks), blockers, exact next actions as commands, open issues. No history (git has it).
5. RESEARCH/DECISIONS: make sure every outcome and decision from this session is there (one line each).
6. `uv run pytest -q && uv run ruff check .`, then commit `docs: handoff <date> — <one-line summary>` and `git push origin main`.
Keep it terse: the next session reads HANDOFF + PROJECT_STATE only.
