# Handoff — 2026-12-08 (session 1, late night)

**Lead:** claude · **Codex worktrees:** none. Leftover sandbox-owned `.pytest_cache` folders in `../kaggle-attrition-lab-{codex,gentf,nested}`
need an elevated takeown (user has the command).

## State (numbers: PROJECT_STATE results block)
- **Benchmark = B0003** (review #5-1): ordinary OOF logit stack (shared folds, NOT nested) of 71 de-duplicated members: ours + 4 CC0 banks
  imported by `attrition.banks` (dimitrios, qiuqiuh: folds verified bijective; zebra5: folds declared; zebra10: 10-fold, flagged).
  Submission file built (`submissions/B0003.csv`), not yet submitted. B0002 public 0.83870 (offset +0.00125).
- **Our own members add nothing** to the bank stack (LOO −0.00001). New work is judged by add-one contribution to the B0003 set.
- GenTF E0019 (d128×3, 10 ep): CV 0.83170, contribution 0 → deprioritized (public GenTF also adds only +0.00003).
- Rejected this session: te_hier (inconclusive), pair TE (E0020), original-data features (E0021). Stackers: all fitted ones within 1e-5.

## In flight
- Nothing running.

## Findings since the B0003 benchmark (review #6)
- Error analysis (docs/analysis/2026-12-08-b0003-errors.md): no residual structure survives OOF; residual GBM on raw features −3.7e-5.
- Codex T022 challenge (docs/reviews/2026-12-08-codex-T022-challenge.md): 7 independent hypotheses, none beats noise.
- E0023 zebra k8/k9 rebuild 0.83550 (rejected; add-one ≈0). E0022 max_bin rejected. Banks pinned (configs/bank_pins.json), D007.
- Conclusion: B0003 ≈ attainable ceiling for these model classes; private-LB spread among top teams ≈ noise.

## Next actions
1. kNN residual smoothing: ONE frozen controlled test (T022 #1) on s7 with placebo; add-one on B0003.
2. Final picks plan: A = B0003 (best CV), B = B0004 (no 10-fold bank) or nnlogit variant; decide on CV + robustness, not public LB.
3. Recheck public notebooks/banks for genuinely new members (non-duplicate by rank corr) every few days.
4. Kaggle GPU for TFMs only with user OK.

## Open issues
- `--subsample` is a FRACTION. Sandbox-owned leftovers in ../kaggle-attrition-lab-{codex,gentf,nested,t021} need elevated takeown (user).
