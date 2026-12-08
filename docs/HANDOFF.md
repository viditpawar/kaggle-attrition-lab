# Handoff — 2026-12-07 (session 1)

**Lead:** claude · **Main worktree:** clean after commit · **Codex worktree:** none

## Done this session
- Plan approved (multi-agent, CV-first). MVP workspace: `src/attrition` (data, cv, features, models, train, evaluate/DeLong,
  tracking, report, submission, manifest), 14 tests green, hygiene pre-commit hook, memory docs, Claude/Codex config.
- uv 0.13.13 + Python 3.12.14 installed. Original dataset downloaded to `data/external/original/` (CC0, NumPy-synthetic, 5,000 rows).

## In flight / blockers
- **User must accept competition rules** at https://www.kaggle.com/competitions/playground-series-s6e12/rules. The download returns "You don't have access".

## Next actions (in order)
1. `kaggle competitions download -c playground-series-s6e12 -p data/raw` → unzip → `uv run python -m attrition.manifest build`.
2. T004 checks (shift, duplicates, ID patterns), then `uv run python -m attrition.cv create --k 5 --seed 42` (and seed 7).
3. E0001 LightGBM baseline + seeds 43/44 → σ_seed into PROJECT_STATE. Hardware benchmark.
4. H01 probe of the original label rule.

## Open issues
- Public/private LB split not confirmed (Kaggle overview "Timeline/Evaluation" pages render via JS; CLI `pages` didn't show it).
