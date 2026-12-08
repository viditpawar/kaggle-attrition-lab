# Review: priorities after MVP — chatgpt — 2026-12-07

Scope: repo state at b5f0430 (relayed by the user; ChatGPT could not see the repo because pushes are blocked).

## Recommendations (summarized)
1. Finish the Codex validation/leakage review.
2. Complete initial data validation and establish reliable CV.
3. Train the first competitive baseline immediately.
4. Reproduce the strongest permitted public solutions rather than rediscovering established techniques.
5. Investigate GLM-init + shallow boosting, staircase patterns, synthetic-generation artifacts, tabular foundation models.
6. Challenge "original target generation is linear": test nonlinear effects, interactions, residual structure.
7. Quantify validation and LB uncertainty rather than assuming it.
8. Evaluate public OOF banks for provenance, fold compatibility, leakage, licensing, diversity.
9. Prioritize by expected AUC gain × cost × evidence.
10. Keep memory updated; push tested milestones where permissions allow.
Goal stated: top-3 private LB. Shift effort from infrastructure to modeling.

## Triage (by lead)
| # | Verdict | Evidence / plan |
|---|---|---|
| 1 | Adopted | Codex T009 running (read-only); triage when it lands |
| 2 | Adopted | T004 now: manifest built (train 699,689×29, test 299,867×28); shift/dup/ID checks before folds |
| 3 | Adopted | E0001 right after folds |
| 4 | Adopted, with a caveat | Reproduce publicly described *techniques* (GLM-init shallow GBDT, pair TE, RealMLP, TabPFN) in our own CV. Public CV/LB claims are unverified until we reproduce them |
| 5 | Adopted | H08, H09, H10, H12 in RESEARCH |
| 6 | Adopted | Our H01 probe said "≈linear" on 5k original rows, where power to detect interactions is low. Re-test on 700k competition rows: depth-1 vs depth-2+ GBDT, GLM-init residual structure |
| 7 | Adopted | σ_seed (3 seeds), fold-resample σ, DeLong SE; public-LB noise by simulating 20% subsamples of OOF |
| 8 | Deferred (phase 6) | Rules allow publicly shared material. Risks: fold mismatch inflates stacked CV, and unknown leakage. Only usable if refit on our folds or validated on a held-out slice |
| 9 | Adopted | ROADMAP Next ordered by expected gain/cost |
| 10 | Partially blocked | Memory updated each milestone; `git push` is denied by the Claude Code auto-mode classifier, so the user must allow it or push manually |
