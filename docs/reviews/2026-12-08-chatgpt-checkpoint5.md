# Review: checkpoint #5 (commit def343d) — chatgpt — 2026-12-08

Scope: B0002 milestone (CV 0.837451, public 0.83870). Relayed by the user.

## Recommendations (summarized)
1. B0002 is the benchmark; judge new models by incremental ensemble contribution (ours add ~0.00002 to the bank).
2. Expand permitted public OOF banks (265-/376-member stacks): provenance, licenses, de-duplication, reproduce strongest components.
3. Compare stackers: signed LR, ridge, non-negative, rank; regularization strengths; diversity-aware selection; never LB-selected weights.
4. Harden banks.py: ID uniqueness/completeness, finite predictions, valid ranges, bijective fold partition, AUC tolerance, source checksums.
5. Don't call bank stacking "strictly nested"; distinguish ordinary OOF stacking from independent confirmation.
6. Nested confirmation must keep outer-validation labels out of early stopping.
7. Continue E0019 GenTF, E0022 high-resolution XGB; stronger GenTF, TabPFN/TFMs, TabM, GA2M, DeepFM.
8. Use Kaggle GPUs when beneficial and authorized; compute cost vs ensemble contribution.
9. Deprioritize original-data features.
10. Update HANDOFF/PROJECT_STATE for B0002.

## Triage (by lead)
| # | Verdict | Evidence / action |
|---|---|---|
| 1 | **Adopted** | Acceptance for new members = leave-one-out / add-one contribution to the B0002 member set (`ensemble --ablate`), alongside single-model D006 for features |
| 2 | Adopted | Candidates from the intel register: `qiuqiuh/s6e12-gentf-surprise-oof-audit-bank` (ships `folds_5_seed42`, verified identical to ours), `superduperspacezebra/*` (filenames say 10-fold → refit-only or test-only), `jinusun` GenTF (code only). Import order: fold-identical first; de-dup at OOF rank-corr ≥0.999 against everything already imported |
| 3 | Adopted | Stacker comparison on the B0002 set: logit at several C, non-negative logit, rankavg, hill; nested-CV scored; the choice is made on CV only (recorded in RESEARCH) |
| 4 | Adopted (done in this batch) | `banks.py`: unique + complete ids (train/test), finite values, range check, bijective fold mapping, |reported − recomputed| ≤ 1e-6, sha256 of every source file stored in `artifacts/banks/<name>.json` and checked against a pinned value in `BANKS` |
| 5 | Adopted | Wording fixed: B0002 is "ordinary OOF stacking (shared folds)". Independent confirmation exists only for our refittable members (`attrition.nested`); for bank stacks we report the parameter-free rankavg floor |
| 6 | Adopted (check) | Inner models early-stop only on an inner fold (fold k rows are removed before `cv_predict`). The outer-fold OOF of each member was early-stopped on fold k itself (H16 optimism ≈2e-5 per member); strict mode = members with fixed iterations (E0016-style). Noted in the nested report |
| 7 | Adopted | E0019 and E0022 running/queued; TabM/RealMLP retraining next; TabPFN limited by 4 GB VRAM and 700k rows → Kaggle GPU candidate |
| 8 | Pending user OK | Kaggle notebooks run on the user's account quota: asked; not started |
| 9 | Adopted | H19 closed (E0021) |
| 10 | Adopted | This batch |

**Update:** nested check B0001 outer fold 0 → nested 0.8369496 vs standard 0.8369494 (Δ +2e-7): indirect leakage not measurable at this scale.
