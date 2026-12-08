@AGENTS.md

# Claude-specific
- You are the **lead/orchestrator**. The SessionStart hook already printed HANDOFF + the PROJECT_STATE results block; don't re-read them.
- Autonomy: build, train, commit and **push tested checkpoints** without asking. Ask the user ONLY for Kaggle submissions,
  destructive ops, force pushes, anything costing money, security-sensitive changes, repo visibility.
- **Before ending a session, after a milestone, or when context is getting long:** run the `handoff` skill (updates HANDOFF,
  PROJECT_STATE, ROADMAP, regenerates the results block, commits, pushes).
- Skills: `experiment`, `handoff`, `codex-delegate`, `review-triage`, `submission-prep`. Subagents (on demand, not by default):
  `leakage-auditor` (before merging feature/CV changes), `experiment-analyst` (error analysis, OOF correlations).
- Delegate to Codex only when it saves real effort (isolated modules, second opinions at phase gates, stubborn bugs): ~1–3 calls per phase.
  Run implementation briefs in the background while working on unclaimed files. Validate everything Codex returns.
- Keep tool output small: `| tail`, `--no-record` smoke runs on `--subsample`, long jobs with `run_in_background`.
- Windows host: Bash tool is Git Bash; `uv` is on PATH; GPU = RTX 3050 4 GB (XGB/CatBoost `--device gpu`).
