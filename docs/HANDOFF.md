# Handoff — 2026-12-08 (session 1, night)

**Lead:** claude · **Codex worktrees:** none. Leftover sandbox-owned `.pytest_cache` folders in `../kaggle-attrition-lab-{codex,gentf,nested}` need an elevated takeown (user).
`../kaggle-attrition-lab-codex`, `../kaggle-attrition-lab-gentf` (locked .venv only, unregistered): delete with user OK.

## State (numbers: see the PROJECT_STATE results block)
- Best single: CatBoost d4 + te_num (E0015); best blend B0001 (6 members, public 0.83824).
- te_num gain confirmed on the 2nd fold scheme for LGBM and CatBoost.
- Rejected/inconclusive this batch: te_hier (E0017/E0018 inconclusive), screened pair TE (E0020 rejected, −0.00012).
- B0001 leave-one-out (`ensemble --ablate`): E0013 +0.000057, E0008 +0.000055, others ≤ +0.000015 → diversity matters more than single-model CV.
- The user submits manually; Claude gives file + estimate (LB ≈ CV + 0.0014–0.0016).

## In flight (background; each records itself)
- E0021 XGB d2 + te_num + `orig_te` (original-data per-value rates + original-fitted LR margin; LR alone = 0.814 AUC on train).
- E0019 GenTF (10 epochs, 4 orders, d128×3) queued after E0021: ~2.5 h on the RTX 3050; log `artifacts/logs/E0019.log`.
- Nested check B0001 outer fold 0 running (`artifacts/logs/nested_B0001.log`, json `artifacts/nested/B0001_outer0.json`).

## Next actions
1. E0021 done: rejected (orig_te −0.00020). Original data is now tested as rows, GLM init, GLM feature and lookup features: none helps.
2. E0019: own CV, then `ensemble --ablate` with B0001 members + E0019; record a new blend if it adds.
3. T020: review diff, commit on the branch, `uv run pytest` in main after merge; run nested check on the best blend.
4. T017 public OOF-bank audit (review #4-4): download to an isolated folder, license, de-dup by correlation, fold check.
5. TabM GPU run; GA2M-style LR with screened pairs (pairs failed for GBDT, untested for LR).

## Open issues
- `--subsample` is a FRACTION (0.02), not a row count. A mistaken `20000` ran a full unrecorded GenTF job (stopped).
- Kaggle GPU for larger GenTF (192–256 wide) would use the user's account quota → ask first.
