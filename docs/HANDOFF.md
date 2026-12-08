# Handoff — 2026-12-08 (session 1, late night)

**Lead:** claude · **Codex worktrees:** none. Leftover sandbox-owned `.pytest_cache` folders in `../kaggle-attrition-lab-{codex,gentf,nested}`
need an elevated takeown (user has the command).

## State (numbers: PROJECT_STATE results block)
- **Benchmark = B0003** (review #5-1): ordinary OOF logit stack (shared folds, NOT nested) of 71 de-duplicated members: ours + 4 CC0 banks
  imported by `attrition.banks` (dimitrios, qiuqiuh: folds verified bijective; zebra5: folds declared; zebra10: 10-fold, flagged).
  Public: B0003 **0.83888** (best, ≈#122), B0004 0.83884, B0002 0.83870.
- **Our own members add nothing** to the bank stack (LOO −0.00001). New work is judged by add-one contribution to the B0003 set.
- GenTF E0019 (d128×3, 10 ep): CV 0.83170, contribution 0 → deprioritized (public GenTF also adds only +0.00003).
- Rejected this session: te_hier (inconclusive), pair TE (E0020), original-data features (E0021). Stackers: all fitted ones within 1e-5.

## In flight
- Nothing running.

## Review #7 batch (2026-12-08) — all recorded in RESEARCH
- Public: B0003 0.83888 (≈#135/1148 at 19:45 UTC; #3 = 0.83907), B0004 0.83884.
- ≈0 add-one: TabICL pilot, Codex T026 (5 families), kNN residual (placebo-controlled), 5-seed bag, 69 new public members, E0023.
- dimitrios v2 pinned + imported (tag dm2); B0005 = B0003 + 3 members: +0.0000097, p=0.30 → inconclusive.
- Pilot scripts: scripts/pilots/ (fold0_addone, tabicl_pilot, t026_*, copula_oof, scout_banks, knn_residual).

## Next actions
1. Own field-order transformer ensemble (lead m028): reuse GenTF tokenizer, discriminative head, ≥8 orders; gate = add-one > +2e-5.
2. P(top-3) simulation for final-pick strategy (OOF resampling of public/private split); picks not before Dec 28.
3. Re-sweep banks (scripts/pilots/scout_banks.py) around Dec 11.

## Open issues
- `--subsample` is a FRACTION. Sandbox-owned leftovers in ../kaggle-attrition-lab-{codex,gentf,nested,t021,t026} need elevated takeown (user).
