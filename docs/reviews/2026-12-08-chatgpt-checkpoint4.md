# Review: checkpoint #4 (commit ffbe3a9) — chatgpt — 2026-12-08

Scope: repo at ffbe3a9 (s7 confirmations, intel register, te_hier, GenTF merge). Relayed by the user.

## Recommendations (summarized)
1. rankavg-vs-logit difference does not bound indirect meta-validation leakage → independent holdout or strictly nested confirmation of the strongest ensemble.
2. Benchmark GenTF runtime/VRAM on one fold before full training; reduce per-epoch validation; explore Kaggle GPUs for larger architectures.
3. Pair selection happens before inner TE cross-fitting → check it does not create material training-feature optimism.
4. Prioritize reproducing the strongest permitted public OOF banks/notebooks; many leaderboard notebooks share the same prediction files → not independent models.
5. Independent complements to the banks: GenTF, generative LLR, GA2M, TabM, DeepFM, TFMs, regularized interaction models.
6. Test original-data-derived features instead of deferring them.
7. Refresh HANDOFF + regenerate PROJECT_STATE after each experiment batch.
8. Track compute cost, runtime and incremental ensemble contribution; prioritize what can close the gap.
9. Continue autonomously; save + triage this review.

## Triage (by lead)
| # | Verdict | Evidence / action |
|---|---|---|
| 1 | **Adopted — correction accepted** | Right: the rankavg↔logit gap measures how much weight fitting changes the score, not how much of it is leakage; the leak-free statement we can make is only that the parameter-free rankavg blend (0.83676) has no meta-fitting. T020: strictly nested confirmation — for each outer fold k, every member is retrained with inner CV on the other 4 folds, blend weights are fitted on those inner OOFs (models never saw fold k), then applied to the outer OOF of fold k. Delegated to Codex (isolated module `attrition/nested.py`); run on the final candidate ensembles |
| 2 | Adopted (mostly done) | Codex benchmarked one locked fold before any full run: 131 s/epoch, 85.6 s for 8-order scoring of 140k rows, 689 MiB peak (docs/logs codex-T014). Added `val_every` (default: last epoch only; was every epoch ≈30% overhead). Kaggle GPUs (T4/P100 16 GB) for 192–256-wide models: proposed to the user (uses their account quota) — not started without OK |
| 3 | Adopted (measure) | Validation/test rows are never used for screening, so outer CV stays unbiased; the risk is only training-side optimism (selected cells' chance excess is shared across inner folds). Diagnostic: per selected pair, AUC of the TE feature on training rows (inner cross-fit) vs on the validation fold, compared with the same gap for unselected te_num features. Run on fold 0 after E0020; if the gap is material, add `screen_on: half` (screen on a disjoint half, encode with the other) |
| 4 | Adopted (next after GenTF launch) | T017: download candidate banks to an isolated folder (CSV/parquet only; no pickles), record license + provenance, de-duplicate by prediction correlation (≥0.999 = same model), verify fold compatibility against `skf_k5_s42` (per-fold AUC pattern and, where fold ids exist, exact match). Banks that share files count once. Used only through the nested/holdout check from #1 |
| 5 | Adopted | GenTF running (T015); TabM next on GPU; GA2M-like = per-value LR + screened pairs (E0020 features feed it); DeepFM/TFMs ranked after measured GenTF/TabM contribution |
| 6 | Adopted (running) | `orig_te` step: per-value attrition rates from the original dataset (labels of the original only, so no fold leakage) for every feature, plus the original-fitted GLM margin already available (`glm.fit_on: original`). E0021 on XGB d2 + te_num |
| 7 | Adopted | HANDOFF rewritten + `report --update-state` in this batch; the handoff skill runs after every experiment batch |
| 8 | Adopted | `report` shows runtime; `ensemble --ablate` prints each member's leave-one-out contribution to the blend |
| 9 | Adopted | unchanged |

## Status update — 2026-12-08 (review re-sent by the user; no new items)
| # | Status now |
|---|---|
| 1 | `attrition.nested` merged (Codex T020; 28/28 tests; train refactor byte-identical); running on B0001 outer fold 0. For bank stacks (members not refittable) the parameter-free rankavg is the leak-free floor: B0002 logit 0.83745 vs rankavg 0.83721 |
| 2 | Done: single-fold benchmark before full training (131 s/epoch, 689 MiB); `val_every` added (last epoch only by default). Kaggle GPU still awaiting user OK |
| 3 | Measured (fold 0): selected-pair TE train−val AUC gap +0.0004 vs −0.0008 for te_num controls, within single-fold noise; E0020 rejected for GBDT anyway |
| 4 | First CC0 bank imported with verification (`attrition.banks`): identical folds, 17/17 AUCs reproduced → B0002 CV 0.83745, public 0.83870. Next banks get de-duplicated by OOF rank correlation (≥0.999 = same model) before import |
| 5 | GenTF E0019 training; RealMLP/TabM retraining next (bank versions beat ours by 0.0005–0.0007) |
| 6 | Done: E0021 rejected (−0.00020, 0/5) |
| 7 | Done: HANDOFF rewritten, PROJECT_STATE regenerated after each batch |
| 8 | Done: runtime (min) column in `report`; `ensemble --ablate` leave-one-out contributions |
