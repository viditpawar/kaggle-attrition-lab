# Review: checkpoint #6 (commit fe58734) — chatgpt — 2026-12-08

Scope: B0003 benchmark, E0022, nested fold-0 result. Relayed by the user.

## Recommendations (summarized)
1. Detailed B0003 OOF error analysis: regions, risk groups, interactions, ranking errors where all models fail.
2. Reproduce zebra k8/k9 (hierarchical EB staircase TE, exact pair tokens, 3-way residual TE, LightGBM extra-trees).
3. Investigate BPE tokenization, PMI interactions, regularized additive interaction models, TFMs.
4. Codex on genuinely independent hypotheses; challenge dominant assumptions.
5. Evaluate new models by add-one to B0003, standalone CV, residual diversity, runtime, robustness.
6. B0003 with vs without the 10-fold bank; keep source fold provenance distinct from assigned 5-fold ids.
7. Pin SHA256 + dataset versions for all banks; enforce in import code.
8. B0001 fold-0 nested result does not make B0003 leakage-free; keep the distinction.
9. Deprioritize GenTF scaling, tree tuning, original-data features.
10. Targeted research into newly published solutions; avoid redundant bank copies.
11. Keep handoff docs current; commit/push milestones.

## Triage (by lead)
| # | Verdict | Evidence / action |
|---|---|---|
| 1 | Adopted | `experiment-analyst` subagent on `artifacts/oof/B0003.parquet` + raw features: per-feature/value residual maps, pairwise residual heatmaps, rank-error slices, member disagreement; report → `docs/analysis/2026-12-08-b0003-errors.md` |
| 2 | Adopted (lead) | T021: `hpvte` (EB staircase over value→integer→bin→global), `pair_tok` (exact pair tokens, inner-cross-fit TE), `res3` (3-way residual TE vs additive fit); LGBM extra_trees d5; judged by add-one |
| 3 | Adopted, ordered | PMI pair screening is label-free (can use train+test) → cheap; BPE of income digits partially covered by GenTF tokenizer; TFMs need GPU memory → after Kaggle-GPU decision |
| 4 | Adopted | Codex T022 (read-only challenge): falsifiable alternatives to "additive per-value + low-order interactions" (generator artifacts, row-level consistency, conditional-distribution structure, label noise), each with a ≤30-min test |
| 5 | Adopted | Standard report per new model: standalone CV, D006 vs parent, add-one (logit + nnlogit) to the B0003 set, max rank-corr to existing members, runtime |
| 6 | Adopted | Without zebra10: logit 0.837561 (51 members) vs 0.837704 with. Stored artifacts carry OUR fold ids (needed for stacking); source provenance (`fold_check`: verified / declared / mismatched-10-fold) lives in `artifacts/banks/<name>.json` and the pinned `configs/bank_pins.json`. B0003-no10 kept as the hedge candidate |
| 7 | Adopted (this batch) | `configs/bank_pins.json`: per bank dataset version + sha256 of every file used; import refuses unpinned or mismatched files |
| 8 | Adopted | Docs say: B0001 nested check covers our 6 refittable members only; B0003 is ordinary OOF stacking with shared/mismatched folds |
| 9 | Adopted | — |
| 10 | Adopted | Recheck public notebooks after the next milestone (intel register), new banks only if they add non-duplicate members |
| 11 | Adopted | — |
