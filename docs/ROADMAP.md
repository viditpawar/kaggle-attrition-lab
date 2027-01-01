# Roadmap

> **Competition over: 55th of 3,524, private 0.83903 (B0025).** Details and lessons: docs/analysis/2027-01-01-final-results.md. No open tasks. Rows below are historical.

Owner: `claude` (lead), `codex`, `user`. **Files** = what the task claims while active; no two active tasks claim the same file.

## Phases (targets)
| Phase | Dates | Exit criterion |
|---|---|---|
| 0 Setup (MVP workspace) | Dec 7–8 | tests green, data + manifest, folds locked, pushed |
| 1 EDA + shift/dup/ID checks + original-data probe | Dec 8 | findings in RESEARCH; Codex challenge #1 triaged |
| 2 Baselines + noise floor + HW benchmark | Dec 8–9 | σ_seed known; device choices recorded |
| 3 Feature engineering & external data | Dec 9–14 | each idea accepted/rejected with run ids |
| 4 Diverse models (CatBoost-cat, XGB, RealMLP/TabM, LR crosses) | Dec 13–19 | low-correlation OOFs |
| 5 HPO (subsample search → full-CV confirm) | Dec 15–21 | tuned configs |
| 6 Ensembling (rank-avg, CV'd hill-climb, stacking, seed bags) | Dec 20–27 | best ensemble CV; Codex challenge #2 |
| 7 Error analysis | ongoing | feeds phase 3 |
| 8 Final selection (freeze Dec 30; A = best CV, B = robust hedge) | Dec 28–31 | 2 picks selected (user approves submits) |

## Active
| ID | Task | Owner | Files |
|---|---|---|---|
| T036 | Overnight supervisor (user-launched, Dec 25–26): late banks, shrinkage, GPT-2, audit; stops 08:00 local | codex (worktree ../kaggle-attrition-lab-codex/t036, branch codex/T036-late-bank) | its worktree only |

## Next
| ID | Task | Owner |
|---|---|---|
| T039 | Dec 28 bank re-sweep (scout_banks.py with BASE=B0018, SB_ONLY for new super-bank members); import only joint gain > +2e-5 on ≥4/5 folds, then D006 vs B0018 | claude |
| T033 | Final picks Dec 28–30: memo docs/analysis/2026-12-26-final-picks.md (Pick 1 B0018, Pick 2 B0015 or B0003; public LB unusable, see memo §1) | user decides; claude prepares |

## Done
| ID | Task | Evidence |
|---|---|---|
| T037–T038 | Fold-mismatch inflation + lineage detector (zebra10 nested, no inflation); Dec-26 sweep → B0011–B0013; L2 strength → B0015 (CV 0.837895); inflation bound B0014; T040 kitchen-sink → B0017 (CV 0.837968) → B0018 (0.838015) | RESEARCH 2026-12-26 rows; docs/analysis/2026-12-26-final-picks.md |
| T032, T034, T035 | Dec-14 sweep (B0007, B0008); lbsim v2 merged; big-stack C=0.01 | RESEARCH 2026-12-14 rows |
| T028–T029 | lbsim private-LB simulation + Codex audit; audit fixes (iid sampling, midrank AUC, exact own-row match, MC SE/ties) | docs/reviews/2026-12-08-codex-T029-lbsim-audit.md; RESEARCH T028 row |
| T030 | TabPFN: dropped by the user (no licence registration) | D008 update 2026-12-14 |
| T031 | Codex method review (no credible lead); its pilot rejected on 5 folds | docs/reviews/2026-12-08-codex-T031-method-review.md; RESEARCH |
| T015–T017 | GenTF E0019 (rejected), feature experiments E0017–E0022, bank audit → banks.py + B0002–B0005 | RESEARCH 2026-12-07/08 |
| T018–T019 | Superseded: TabM/RealMLP/seed bags covered by bank members + seed-bag test (no ensemble value) | RESEARCH 2026-12-08 |
| T001 | MVP workspace | commits 9ba4de1, 3539a9b |
| T003–T005 | Data download, manifest, validation, folds locked | 72e5ac7; RESEARCH T004 row |
| T006 | E0001 baseline + σ_seed | results.csv; D006 |
| T007 | Hardware benchmark (XGB-GPU ≈3× LGBM-CPU) | RESEARCH |
| T008 | Original label probe (H01) | RESEARCH outcomes |
| T020 | Strictly nested blend check (Codex, merged) — B0001 fold 0: no measurable meta-leak | nested.py |
| T021–T026 | zebra rebuild (E0023), T022 challenge, kNN residual, bank delta sweep, TabICL pilot, Codex novel families: all ≈0 add-one | RESEARCH 2026-12-08 |
| T009 | Codex leakage audit (T009b) + triage | docs/reviews/2026-12-07-codex-leakage-audit.md |
| T010 | External research sweep (first pass) | RESEARCH external sources |
| T011 | RealMLP + TabM wrappers (Codex, reviewed) | 7ff730f |
| T012 | Experiments E0002–E0016 (depth, additivity, GLM init, te_num, CatBoost, H16) | results.csv |
| T013 | Codex public-notebook intel audit | docs/intel/2026-12-07-codex-T013-public-notebooks.md |
| T014 | GenTF model (Codex, reviewed, merged) | merge dd0e71d; tests 25/25 |
