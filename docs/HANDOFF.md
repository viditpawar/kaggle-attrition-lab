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
- Nested check of B0001 on outer fold 0 (`python -m attrition.nested`; log `artifacts/logs/nested_B0001.log`, buffered).
- E0022 (XGB d2 te_num max_bin 4096) starts automatically when `artifacts/nested/B0001_outer0.json` appears.

## Next actions (differentiation, by expected add-one value)
1. Reproduce the strongest bank family ourselves (zebra k8/k9: hierarchical EB staircase per-value TE + exact pair tokens + 3-way residual
   TE, LightGBM extra-trees d5 → 0.83705) and check add-one to B0003; variants with a different inductive bias add more than copies.
2. E0022 verdict (single-model D006 + add-one).
3. Error analysis on B0003 OOF (experiment-analyst): where do all members fail together? Target those slices.
4. Pin sha256 for qiuqiuh/zebra in `BANKS` (hashes are in `artifacts/banks/*.json`).
5. Kaggle GPU (bigger NNs/TFMs) only if the user approves.

## Open issues
- `--subsample` is a FRACTION. Nested outer OOFs were early-stopped on the scored fold (≈2e-5/member; review #5-6).
