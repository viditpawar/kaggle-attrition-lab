# Handoff — 2026-12-07 (session 1, evening)

**Lead:** claude · **Main worktree:** clean after this commit · **Codex worktree:** none (a stray folder `../kaggle-attrition-lab-codex` holds only an empty .venv; delete with user OK)

## State
- Best single: E0014 XGB-GPU depth2+te_num **0.83636** ≈ E0009 LGBM 0.83635. Best blend (nested CV, unrecorded): 0.83678.
- Public LB: one submission, E0005 → **0.83783** (CV 0.836224, offset +0.00161). Rank ≈ mid-table; top cluster 0.83897 (likely a shared public blend).
- The user submits manually on the website; Claude prepares and validates the file and estimates the score (memory + submission-prep skill).

## In flight
- E0015 CatBoost GPU d4 + te_num (background; records itself on completion).

## Next actions
1. `uv run python -m attrition.evaluate compare E0009 E0014` and `... E0008 E0015` → verdicts via `report --set`.
2. Record blend: `uv run python -m attrition.ensemble --id B0001 --method logit --runs <best set>`; build the submission (`attrition.submission build B0001`), estimate LB = CV + 0.0016, hand it to the user.
3. H16 early-stopping check (fixed iterations); H15 shrunk pair TE on depth 2; TabM on GPU; LR 0.02 + seed bags for final members.

## Open issues
- GLM-init boosting underperforms (E0004 inconclusive, E0013 rejected): suspect train/serve margin mismatch.
- RealMLP undertrained at 20 epochs (E0011); longer runs need Kaggle GPU or a smaller model.
