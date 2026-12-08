# Roadmap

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
| T001 | MVP workspace, memory docs, Claude/Codex config | claude | all (bootstrap) |
| T002 | Accept competition rules on kaggle.com | user | — |

## Next
| ID | Task | Owner |
|---|---|---|
| T003 | Download data, build manifest, schema/dtype review | claude |
| T004 | Adversarial validation train↔test, original↔synthetic; duplicates; ID↔target/feature patterns | claude |
| T005 | Create folds `skf_k5_s42` (+ `skf_k5_s7` for re-confirmation) | claude |
| T006 | E0001 LightGBM baseline + seeds 43/44 (σ_seed) | claude |
| T007 | Hardware benchmark: LGBM-CPU vs XGB/CatBoost CPU/GPU | claude |
| T008 | Probe original label rule (LR/shallow trees on original; transfer to competition data) | claude |
| T009 | Codex challenge #1: CV/leakage design review (read-only) | codex |
| T010 | External research sweep (sources → RESEARCH "External sources") | claude |

## Done
| ID | Task | Evidence |
|---|---|---|
