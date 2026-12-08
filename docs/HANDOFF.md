# Handoff — 2026-12-07 (session 1)

**Lead:** claude · **Main worktree:** clean except this handoff · **Codex worktree:** none · **Unpushed commits:** 9ba4de1, 3539a9b (+ this)

## Done this session
- MVP workspace: `src/attrition` (data+manifest, immutable folds, features, LGBM/XGB/CatBoost/LogReg, GLM margins as
  init score/feature, train CLI → results.csv/registry.jsonl, DeLong compare, report, submission validator). 17 tests green.
- Claude config (`.claude/`: settings, SessionStart hook, 5 skills, 2 subagents), AGENTS.md/CLAUDE.md, memory docs, hygiene pre-commit hook.
- uv 0.13.13 + Python 3.12.14. Original dataset in `data/external/original/` (CC0, NumPy-synthetic, 5,000 rows).
- H01 probe: original label ≈ additive linear-logistic (LR 0.7721 ≈ additive GBDT 0.7739, 5×3 CV). Public-forum sweep → H07–H13 (RESEARCH.md).

## In flight
- Codex T009 read-only review of CV/leakage design → `docs/reviews/2026-12-07-codex-cv-leakage-design.md` (triage pending).

## Blockers (user)
1. Accept competition rules: https://www.kaggle.com/competitions/playground-series-s6e12/rules ("You don't have access" until then).
2. `git push` is refused by Claude Code's auto-mode safety classifier despite user authorization. Commits are local only.

## Next actions (in order)
1. Triage the Codex review (review-triage skill).
2. After rules are accepted: `kaggle competitions download -c playground-series-s6e12 -p data/raw` → unzip → `uv run python -m attrition.manifest build`.
3. T004: adversarial validation train↔test and original↔synthetic, duplicates, ID↔target/feature patterns, integer "staircase" (H09). Then
   `uv run python -m attrition.cv create --k 5 --seed 42` and `--seed 7`.
4. E0001 LGBM baseline + seeds 43/44 (σ_seed); E0002 shallow LGBM + GLM init (H08). Hardware benchmark (T007).

## Open issues
- Public/private split not confirmed by the host (a forum post simulates 20/80).
- LogReg model wrapper has no imputer (fine for raw features; counts on original rows would be NaN).
